"""Bounded multipart uploads and verified, detached RGB images."""

import io
import struct
import warnings
from contextlib import closing

from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

from backend.security import MAX_MULTIPART_BYTES, ApiError

MAX_IMAGE_BYTES = 10_000_000
MAX_IMAGE_PIXELS = 20_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
MIME_BY_FORMAT = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}
MIME_ALIASES = {
    "image/x-ms-bmp": "image/bmp",
    "image/x-bmp": "image/bmp",
    "image/jpg": "image/jpeg",
}
ALLOWED_FORMATS = tuple(MIME_BY_FORMAT)


def _webp_header_size(data: bytes) -> tuple[int, int] | None:
    """Parse canvas dimensions from an RFC 9649 WebP header before decoder allocation."""
    if len(data) < 25 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    if chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        return (
            struct.unpack_from("<H", data, 26)[0] & 0x3FFF,
            struct.unpack_from("<H", data, 28)[0] & 0x3FFF,
        )
    if chunk == b"VP8X" and len(data) >= 30:
        width = struct.unpack_from("<I", data[24:27] + b"\x00", 0)[0] + 1
        height = struct.unpack_from("<I", data[27:30] + b"\x00", 0)[0] + 1
        return width, height
    if chunk == b"VP8L" and data[20] == 0x2F:
        bits = struct.unpack_from("<I", data, 21)[0]
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


class _ImageMultipart(MultiPartParser):
    # The bounded stream keeps uploads in RAM, including on cancellation.
    spool_max_size = MAX_MULTIPART_BYTES + 1
    complete = False

    def on_end(self) -> None:
        self.complete = True


async def read_upload(request: Request) -> tuple[bytes, str]:
    content_types = request.headers.getlist("content-type")
    if (
        len(content_types) != 1
        or content_types[0].split(";", 1)[0].strip().lower() != "multipart/form-data"
    ):
        raise ApiError(
            422, "invalid_input", "Cần gửi một ảnh bằng multipart/form-data."
        )
    parser = _ImageMultipart(
        request.headers, request.stream(), max_files=1, max_fields=0
    )
    try:
        form = await parser.parse()
        items = form.multi_items()
        if (
            not parser.complete
            or len(items) != 1
            or items[0][0] != "image"
            or not isinstance(items[0][1], UploadFile)
        ):
            raise ApiError(422, "invalid_input", "Cần đúng một tệp trong trường image.")
        upload = items[0][1]
        raw_mime = (upload.content_type or "").split(";", 1)[0].strip().lower()
        mime = MIME_ALIASES.get(raw_mime, raw_mime)
        if mime not in MIME_BY_FORMAT.values():
            raise ApiError(
                415, "unsupported_image", "Chỉ hỗ trợ ảnh JPEG, PNG, WebP hoặc BMP."
            )
        data = await upload.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise ApiError(413, "payload_too_large", "Ảnh vượt giới hạn 10 MB.")
        return data, mime
    except MultiPartException as error:
        raise ApiError(
            422, "invalid_input", "Dữ liệu multipart không hợp lệ."
        ) from error
    finally:
        # Starlette tracks unfinished parts here; FormData omits them on truncated EOF.
        for file in parser._files_to_close_on_error:
            file.close()


def decode_image(data: bytes) -> Image.Image:
    if len(data) > MAX_IMAGE_BYTES:
        raise ApiError(413, "payload_too_large", "Ảnh vượt giới hạn 10 MB.")
    webp_size = _webp_header_size(data)
    if webp_size is not None and webp_size[0] * webp_size[1] > MAX_IMAGE_PIXELS:
        raise ApiError(
            413, "image_too_large", "Ảnh vượt giới hạn 20 triệu điểm ảnh."
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with closing(
                Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
            ) as source:
                image_format = source.format
                if image_format not in MIME_BY_FORMAT:
                    raise ApiError(
                        415,
                        "unsupported_image",
                        "Chỉ hỗ trợ ảnh JPEG, PNG, WebP hoặc BMP.",
                    )
                if getattr(source, "is_animated", False):
                    raise ApiError(
                        415,
                        "unsupported_image",
                        "Vui lòng chọn ảnh JPEG, PNG, WebP hoặc BMP tĩnh.",
                    )
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise ApiError(
                        413, "image_too_large", "Ảnh vượt giới hạn 20 triệu điểm ảnh."
                    )
                source.verify()
            with closing(
                Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
            ) as source:
                source.load()
                with closing(ImageOps.exif_transpose(source)) as oriented:
                    if (
                        oriented.mode in ("RGBA", "LA", "PA")
                        or "transparency" in oriented.info
                    ):
                        with closing(oriented.convert("RGBA")) as rgba:
                            result = Image.new("RGB", rgba.size, (255, 255, 255))
                            result.paste(rgba, mask=rgba.getchannel("A"))
                    else:
                        result = oriented.convert("RGB")
                    result.format = image_format
                    return result
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as error:
        raise ApiError(
            413, "image_too_large", "Ảnh vượt giới hạn 20 triệu điểm ảnh."
        ) from error
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        EOFError,
    ) as error:
        raise ApiError(
            422, "invalid_input", "Tệp ảnh rỗng, hỏng hoặc không đọc được."
        ) from error
