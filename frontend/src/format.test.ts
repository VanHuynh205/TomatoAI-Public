import { expect, test } from 'vitest';
import { className, fileSize, modelLabel, percent } from './format';

test('file sizes use decimal units matching the 10 MB limit', () => {
  expect(fileSize(9)).toBe('9 B');
  expect(fileSize(245_600)).toBe('246 KB');
  expect(fileSize(3_450_000)).toBe('3,5 MB');
  expect(fileSize(10_000_000)).toBe('10 MB');
});

test('model label shortens dated group IDs and keeps unknown IDs whole', () => {
  expect(modelLabel('g2-leaf-v4-20261130-g2_v4_b_fresh384-diag-ep30-ema')).toBe('G2 · 30/11/2026');
  expect(modelLabel('cnn-bigru-20261118-g2-convnext_tiny_axial_bigru')).toBe('G2 · 18/11/2026');
  expect(modelLabel('dinov3-field-v1')).toBe('dinov3-field-v1');
});

test('class names come from the care catalog with ID fallback', () => {
  expect(className('late_blight')).toBe('Mốc sương');
  expect(className('fixture_other')).toBe('fixture_other');
  expect(percent(0.945)).toBe('94,5%');
});
