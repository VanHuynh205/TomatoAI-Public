from PIL import Image, ImageDraw

from ai.fruit_crop import union_box, white_background_fruit_box


def _fruit_image() -> Image.Image:
    img = Image.new("RGB", (600, 400), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.ellipse((200, 270, 400, 310), fill=(150, 150, 150))
    draw.ellipse((200, 80, 400, 280), fill=(200, 40, 30))
    return img


def test_whitebg_box_covers_fruit_excludes_grey_shadow() -> None:
    box = white_background_fruit_box(_fruit_image())
    assert box is not None
    left, top, right, bottom = box
    assert 196 <= left <= 204
    assert 76 <= top <= 84
    assert 396 <= right <= 404
    assert bottom <= 286


def test_whitebg_box_includes_dark_lesion_at_edge() -> None:
    img = _fruit_image()
    ImageDraw.Draw(img).ellipse((375, 155, 425, 205), fill=(40, 30, 25))
    box = white_background_fruit_box(img)
    assert box is not None
    assert box[2] >= 421


def test_whitebg_box_none_on_blank_white() -> None:
    assert (
        white_background_fruit_box(Image.new("RGB", (300, 300), (245, 245, 245)))
        is None
    )


def test_whitebg_box_none_on_near_white_frame_with_dark_artifact() -> None:
    img = Image.new("RGB", (300, 300), (245, 245, 245))
    ImageDraw.Draw(img).rectangle((130, 130, 169, 169), fill=(20, 20, 20))
    assert white_background_fruit_box(img) is None


def test_whitebg_box_full_frame_fruit_returns_whole_image() -> None:
    img = Image.new("RGB", (200, 200), (200, 40, 30))
    assert white_background_fruit_box(img) == (0, 0, 200, 200)


def test_union_box() -> None:
    assert union_box((10, 20, 50, 60), (0, 30, 40, 90)) == (0, 20, 50, 90)
