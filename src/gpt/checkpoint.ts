import { TinyGPT } from "./model";
import { Tokenizer } from "./tokenizer";
import type { CheckpointMetadata } from "./types";

const MAGIC = "TGPT";
const HEADER_SIZE = 8; // 4-byte ASCII magic + 4-byte little-endian uint32 JSON metadata length

/**
 * Compact, exact binary checkpoint format:
 *   [0..4)  "TGPT"
 *   [4..8)  uint32 LE byte length of UTF-8 JSON metadata
 *   [8..8+L) UTF-8 JSON metadata (config, tokenizer, loss stats)
 *   [padded to 4-byte boundary] Float32Array little-endian weights
 */
export function encodeCheckpoint(
  model: TinyGPT,
  tokenizer: Tokenizer,
  meta: Omit<CheckpointMetadata, "version" | "config" | "tokenizer" | "paramCount">
): Uint8Array {
  const fullMeta: CheckpointMetadata = {
    version: 1,
    config: { ...model.config },
    tokenizer: tokenizer.serialize(),
    paramCount: model.totalParams,
    ...meta,
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(fullMeta));
  const weightsOffset = HEADER_SIZE + Math.ceil(jsonBytes.length / 4) * 4;
  const weights = model.getFlatWeights();
  const totalBytes = weightsOffset + weights.byteLength;

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);
  for (let i = 0; i < 4; i++) {
    view.setUint8(i, MAGIC.charCodeAt(i));
  }
  view.setUint32(4, jsonBytes.length, true);

  const bytes = new Uint8Array(buffer);
  bytes.set(jsonBytes, HEADER_SIZE);

  // Write Float32 weights (guaranteed 4-byte aligned)
  const weightView = new Float32Array(buffer, weightsOffset, weights.length);
  weightView.set(weights, 0);

  return bytes;
}

export function decodeCheckpoint(raw: ArrayBuffer | Uint8Array): {
  metadata: CheckpointMetadata;
  tokenizer: Tokenizer;
  model: TinyGPT;
} {
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  if (bytes.byteLength < HEADER_SIZE) {
    throw new Error("Invalid checkpoint: file is too small.");
  }
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== MAGIC) {
    throw new Error(`Invalid checkpoint header: expected "${MAGIC}", received "${magic}".`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jsonLen = view.getUint32(4, true);
  const weightsOffset = HEADER_SIZE + Math.ceil(jsonLen / 4) * 4;
  if (weightsOffset > bytes.byteLength) {
    throw new Error("Invalid checkpoint: truncated metadata header.");
  }

  const jsonText = new TextDecoder().decode(bytes.subarray(HEADER_SIZE, HEADER_SIZE + jsonLen));
  const metadata = JSON.parse(jsonText) as CheckpointMetadata;
  if (metadata.version !== 1) {
    throw new Error(`Unsupported checkpoint version: ${String(metadata.version)}`);
  }

  const remainingBytes = bytes.byteLength - weightsOffset;
  if (remainingBytes % 4 !== 0) {
    throw new Error("Invalid checkpoint: weight byte payload is not aligned to 4 bytes.");
  }
  const floatCount = remainingBytes / 4;
  const weightCopy = new Float32Array(floatCount);
  const slice = bytes.subarray(weightsOffset);
  // Copy into aligned buffer to avoid offset misalignment errors
  new Uint8Array(weightCopy.buffer).set(slice);

  const tokenizer = Tokenizer.deserialize(metadata.tokenizer);
  const model = new TinyGPT(metadata.config);
  model.setFlatWeights(weightCopy);
  return { metadata, tokenizer, model };
}
