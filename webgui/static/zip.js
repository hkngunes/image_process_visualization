"use strict";

/* Zip files, as far as backups need them. They are written without compression,
   as images are compressed already, from parts that the browser need not hold
   in memory. Any file may be given to readZip, so it believes nothing. */
const ZIP_LIMITS = { bytes: 300 * 2 ** 20, entries: 2000 };

const damagedZip = () => new Error(t("This file is damaged or is not a backup."));

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let bit = 0; bit < 8; bit++) n = n & 1 ? (n >>> 1) ^ 0xedb88320 : n >>> 1;
  return n;
});

async function crcOf(blob) {
  const step = 4 * 2 ** 20;
  let crc = -1;
  for (let at = 0; at < blob.size; at += step) {
    const bytes = new Uint8Array(await blob.slice(at, at + step).arrayBuffer());
    for (let i = 0; i < bytes.length; i++) crc = CRC_TABLE[(crc ^ bytes[i]) & 255] ^ (crc >>> 8);
  }
  return ~crc >>> 0;
}

/* Little-endian numbers, each as [bytes, value]. */
function zipRecord(...numbers) {
  const view = new DataView(new ArrayBuffer(numbers.reduce((sum, [bytes]) => sum + bytes, 0)));
  let at = 0;
  for (const [bytes, value] of numbers) {
    if (bytes === 2) view.setUint16(at, value, true);
    else view.setUint32(at, value, true);
    at += bytes;
  }
  return view;
}

/* entries: [{name, blob, crc}] */
function makeZip(entries, date) {
  const time = (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1);
  const day = (Math.max(0, date.getFullYear() - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  const parts = [];
  const directory = [];
  let offset = 0;
  let length = 0;
  for (const { name, blob, crc } of entries) {
    const letters = new TextEncoder().encode(name);
    // Version 2.0, names in UTF-8, stored
    const common = [[2, 20], [2, 0x800], [2, 0], [2, time], [2, day], [4, crc], [4, blob.size], [4, blob.size], [2, letters.length], [2, 0]];
    parts.push(zipRecord([4, 0x04034b50], ...common), letters, blob);
    directory.push(zipRecord([4, 0x02014b50], [2, 20], ...common, [2, 0], [2, 0], [2, 0], [4, 0], [4, offset]), letters);
    offset += 30 + letters.length + blob.size;
    length += 46 + letters.length;
  }
  const end = zipRecord([4, 0x06054b50], [2, 0], [2, 0], [2, entries.length], [2, entries.length], [4, length], [4, offset], [2, 0]);
  return new Blob([...parts, ...directory, end], { type: "application/zip" });
}

/* Name -> entry for readZipEntry. */
async function readZip(blob) {
  if (blob.size > ZIP_LIMITS.bytes) throw new Error(t(`Backups can be up to ${ZIP_LIMITS.bytes / 2 ** 20} MB.`));
  const view = async (from, to) => {
    if (from < 0 || to > blob.size) throw damagedZip();
    return new DataView(await blob.slice(from, to).arrayBuffer());
  };
  const text = (data, at, length) => {
    try {
      // Some programs take accents apart
      return new TextDecoder("utf-8", { fatal: true }).decode(new Uint8Array(data.buffer, at, length)).normalize("NFC");
    } catch { throw damagedZip(); }
  };

  const tailStart = Math.max(0, blob.size - 22 - 65535);  // a comment may follow
  const tail = await view(tailStart, blob.size);
  let at = tail.byteLength - 22;
  while (at >= 0 && !(tail.getUint32(at, true) === 0x06054b50 && at + 22 + tail.getUint16(at + 20, true) === tail.byteLength)) at--;
  if (at < 0) throw damagedZip();
  const count = tail.getUint16(at + 10, true);
  const length = tail.getUint32(at + 12, true);
  const start = tail.getUint32(at + 16, true);
  if (tail.getUint32(at + 4, true) || tail.getUint16(at + 8, true) !== count || count > ZIP_LIMITS.entries
    || start + length !== tailStart + at) throw damagedZip();

  const directory = await view(start, start + length);
  const entries = new Map();
  let next = 0;
  let total = 0;
  for (let n = 0; n < count; n++) {
    if (next + 46 > length || directory.getUint32(next, true) !== 0x02014b50) throw damagedZip();
    const short = (place) => directory.getUint16(next + place, true);
    const long = (place) => directory.getUint32(next + place, true);
    const entry = { blob, flags: short(8), method: short(10), crc: long(16), packed: long(20), size: long(24), offset: long(42) };
    const full = 46 + short(28) + short(30) + short(32);
    if (next + full > length) throw damagedZip();
    const name = text(directory, next + 46, short(28));
    total += entry.size;
    if (entries.has(name) || total > ZIP_LIMITS.bytes || entry.flags & 1 || ![0, 8].includes(entry.method)
      || (entry.method === 0 && entry.packed !== entry.size)) throw damagedZip();
    entries.set(name, entry);
    next += full;
  }
  if (next !== length) throw damagedZip();

  // Each entry also has a header of its own. It has to tell the same, and no two may share bytes.
  let free = 0;
  for (const [name, entry] of [...entries].sort(([, a], [, b]) => a.offset - b.offset)) {
    const head = await view(entry.offset, entry.offset + 30);
    const nameLength = head.getUint16(26, true);
    entry.data = entry.offset + 30 + nameLength + head.getUint16(28, true);
    const later = head.getUint16(6, true) & 8;  // the numbers follow the data, and may be 0 here
    const same = (place, value) => head.getUint32(place, true) === value || (later && head.getUint32(place, true) === 0);
    if (entry.offset < free || entry.data + entry.packed > start
      || head.getUint32(0, true) !== 0x04034b50 || head.getUint16(8, true) !== entry.method
      || !same(14, entry.crc) || !same(18, entry.packed) || !same(22, entry.size)
      || text(await view(entry.offset + 30, entry.offset + 30 + nameLength), 0, nameLength) !== name) throw damagedZip();
    free = entry.data + entry.packed;
  }
  return entries;
}

async function readZipEntry(entry, limit) {
  if (!entry || entry.size > limit) throw damagedZip();
  let content = entry.blob.slice(entry.data, entry.data + entry.packed);
  if (entry.method === 8) {
    const reader = content.stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader();
    const parts = [];
    let size = 0;
    try {
      for (let part = await reader.read(); !part.done; part = await reader.read()) {
        size += part.value.length;
        if (size > entry.size) throw damagedZip();
        parts.push(part.value);
      }
    } catch {
      reader.cancel().catch(() => {});
      throw damagedZip();
    }
    content = new Blob(parts);
  }
  if (content.size !== entry.size || await crcOf(content) !== entry.crc) throw damagedZip();
  return content;
}
