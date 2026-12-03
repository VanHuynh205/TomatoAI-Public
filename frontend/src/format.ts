// Names mirror infra/knowledge/care-v1.json; not_tomato_leaf has no care card.
const CLASS_NAMES: Record<string, string> = {
  bacterial_spot: 'Đốm vi khuẩn',
  early_blight: 'Đốm vòng',
  late_blight: 'Mốc sương',
  leaf_mold: 'Mốc lá',
  septoria_leaf_spot: 'Đốm lá Septoria',
  spider_mites: 'Nhện hai chấm',
  yellow_leaf_curl: 'Vàng xoăn lá',
  healthy: 'Lá khỏe theo nhãn dữ liệu',
  not_tomato_leaf: 'Không phải lá cà chua',
};

const number = (value: number, digits: number) => new Intl.NumberFormat('vi-VN', { maximumFractionDigits: digits }).format(value);

export const className = (id: string) => CLASS_NAMES[id] ?? id;

export const percent = (score: number) => new Intl.NumberFormat('vi-VN', { style: 'percent', maximumFractionDigits: 1 }).format(score);

// Decimal units match the 10 MB (10 000 000 byte) upload limit.
export function fileSize(bytes: number): string {
  if (bytes < 1000) return `${bytes} B`;
  if (bytes < 1_000_000) return `${number(bytes / 1000, 0)} KB`;
  return `${number(bytes / 1_000_000, 1)} MB`;
}

// "g2-leaf-v4-20261130-g2_…" / "cnn-bigru-20261118-g2-…" → "G2 · DD/MM/YYYY"; unknown formats stay whole.
export function modelLabel(version: string): string {
  const match = /(\d{4})(\d{2})(\d{2})-(g\d+)(?:[-_]|$)/i.exec(version);
  return match ? `${match[4].toUpperCase()} · ${match[3]}/${match[2]}/${match[1]}` : version;
}
