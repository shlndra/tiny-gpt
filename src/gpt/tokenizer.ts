import type { SerializedTokenizer, TokenizerMode } from "./types";

/**
 * Clean, zero-dependency Tokenizer supporting both:
 *  - "char": character-level vocabulary (crisp, interpretable attention heatmaps)
 *  - "bpe":  trainable Byte-Pair Encoding subword merges (shorter sequences, richer tokens)
 */
export class Tokenizer {
  readonly mode: TokenizerMode;
  readonly vocab: string[];
  readonly merges: Array<[number, number, number]>;
  private readonly stoi: Map<string, number>;
  private readonly mergeRank: Map<string, { rank: number; mergedId: number }>;

  constructor(serialized: SerializedTokenizer) {
    this.mode = serialized.mode;
    this.vocab = [...serialized.vocab];
    this.merges = serialized.merges ? serialized.merges.map((m) => [m[0], m[1], m[2]]) : [];
    this.stoi = new Map();
    for (let i = 0; i < this.vocab.length; i++) {
      this.stoi.set(this.vocab[i], i);
    }
    this.mergeRank = new Map();
    for (let i = 0; i < this.merges.length; i++) {
      const [a, b, mergedId] = this.merges[i];
      this.mergeRank.set(`${a},${b}`, { rank: i, mergedId });
    }
  }

  get vocabSize(): number {
    return this.vocab.length;
  }

  /** Build a character-level tokenizer sorted deterministically by Unicode code point. */
  static trainChar(text: string): Tokenizer {
    const chars = Array.from(new Set(Array.from(text))).sort((a, b) => a.localeCompare(b) || a.charCodeAt(0) - b.charCodeAt(0));
    if (chars.length === 0) {
      throw new Error("Training corpus must contain at least one character.");
    }
    return new Tokenizer({ mode: "char", vocab: chars });
  }

  /**
   * Train a compact Byte-Pair Encoding (BPE) tokenizer over base characters.
   * Limits merges so vocabSize stays practical for tiny browser-trained GPTs.
   */
  static trainBPE(text: string, targetVocabSize = 160): Tokenizer {
    const baseChars = Array.from(new Set(Array.from(text))).sort(
      (a, b) => a.localeCompare(b) || a.charCodeAt(0) - b.charCodeAt(0)
    );
    if (baseChars.length === 0) {
      throw new Error("Training corpus must contain at least one character.");
    }

    const vocab = [...baseChars];
    const stoi = new Map<string, number>();
    baseChars.forEach((ch, idx) => stoi.set(ch, idx));

    // Split text into whitespace-preserving chunks so merges stay word-aligned
    const rawPieces = text.match(/\S+|\s+/g) ?? [text];
    let sequences: number[][] = rawPieces.map((piece) =>
      Array.from(piece)
        .map((ch) => stoi.get(ch))
        .filter((id): id is number => id !== undefined)
    );

    const merges: Array<[number, number, number]> = [];
    const maxVocab = Math.max(baseChars.length, Math.min(targetVocabSize, 512));

    while (vocab.length < maxVocab) {
      const pairCounts = new Map<string, { a: number; b: number; count: number }>();
      for (let s = 0; s < sequences.length; s++) {
        const seq = sequences[s];
        for (let i = 0; i < seq.length - 1; i++) {
          const a = seq[i];
          const b = seq[i + 1];
          const key = `${a},${b}`;
          const existing = pairCounts.get(key);
          if (existing) {
            existing.count += 1;
          } else {
            pairCounts.set(key, { a, b, count: 1 });
          }
        }
      }

      let best: { a: number; b: number; count: number } | null = null;
      for (const entry of pairCounts.values()) {
        if (!best || entry.count > best.count || (entry.count === best.count && (entry.a < best.a || (entry.a === best.a && entry.b < best.b)))) {
          best = entry;
        }
      }

      if (!best || best.count < 2) break;

      const mergedId = vocab.length;
      vocab.push(vocab[best.a] + vocab[best.b]);
      merges.push([best.a, best.b, mergedId]);

      const nextSequences: number[][] = new Array(sequences.length);
      for (let s = 0; s < sequences.length; s++) {
        const seq = sequences[s];
        const out: number[] = [];
        for (let i = 0; i < seq.length; i++) {
          if (i < seq.length - 1 && seq[i] === best.a && seq[i + 1] === best.b) {
            out.push(mergedId);
            i++;
          } else {
            out.push(seq[i]);
          }
        }
        nextSequences[s] = out;
      }
      sequences = nextSequences;
    }

    return new Tokenizer({ mode: "bpe", vocab, merges });
  }

  static train(text: string, mode: TokenizerMode, targetVocabSize = 160): Tokenizer {
    return mode === "bpe" ? Tokenizer.trainBPE(text, targetVocabSize) : Tokenizer.trainChar(text);
  }

  /** Encode text into token IDs. Unknown characters are skipped cleanly (or fallback when empty). */
  encode(text: string, options?: { dropUnknown?: boolean }): number[] {
    const dropUnknown = options?.dropUnknown ?? true;
    if (this.mode === "char") {
      const ids: number[] = [];
      for (const ch of Array.from(text)) {
        const id = this.stoi.get(ch);
        if (id !== undefined) {
          ids.push(id);
        } else if (!dropUnknown) {
          const fallback = this.stoi.get(" ") ?? 0;
          ids.push(fallback);
        }
      }
      return ids;
    }

    const pieces = text.match(/\S+|\s+/g) ?? [];
    const output: number[] = [];
    for (const piece of pieces) {
      let ids: number[] = [];
      for (const ch of Array.from(piece)) {
        const id = this.stoi.get(ch);
        if (id !== undefined) {
          ids.push(id);
        } else if (!dropUnknown) {
          ids.push(this.stoi.get(" ") ?? 0);
        }
      }
      if (ids.length <= 1) {
        output.push(...ids);
        continue;
      }

      // Greedily apply lowest-rank learned merge until no mergeable pair remains
      while (ids.length >= 2) {
        let bestRank = Infinity;
        let bestMergedId = -1;
        let bestPairA = -1;
        let bestPairB = -1;
        for (let i = 0; i < ids.length - 1; i++) {
          const match = this.mergeRank.get(`${ids[i]},${ids[i + 1]}`);
          if (match && match.rank < bestRank) {
            bestRank = match.rank;
            bestMergedId = match.mergedId;
            bestPairA = ids[i];
            bestPairB = ids[i + 1];
          }
        }
        if (bestMergedId === -1) break;
        const next: number[] = [];
        for (let i = 0; i < ids.length; i++) {
          if (i < ids.length - 1 && ids[i] === bestPairA && ids[i + 1] === bestPairB) {
            next.push(bestMergedId);
            i++;
          } else {
            next.push(ids[i]);
          }
        }
        ids = next;
      }
      output.push(...ids);
    }
    return output;
  }

  encodeWithUnknowns(text: string): { ids: number[]; unknownChars: string[] } {
    const unknownSet = new Set<string>();
    for (const ch of Array.from(text)) {
      if (!this.stoi.has(ch)) unknownSet.add(ch);
    }
    return {
      ids: this.encode(text, { dropUnknown: true }),
      unknownChars: Array.from(unknownSet),
    };
  }

  decode(ids: ArrayLike<number>): string {
    let out = "";
    for (let i = 0; i < ids.length; i++) {
      const piece = this.vocab[ids[i]];
      if (piece !== undefined) out += piece;
    }
    return out;
  }

  tokenString(id: number): string {
    return this.vocab[id] ?? "";
  }

  serialize(): SerializedTokenizer {
    const data: SerializedTokenizer = {
      mode: this.mode,
      vocab: [...this.vocab],
    };
    if (this.mode === "bpe" && this.merges.length > 0) {
      data.merges = this.merges.map((m) => [m[0], m[1], m[2]]);
    }
    return data;
  }

  static deserialize(data: SerializedTokenizer): Tokenizer {
    return new Tokenizer(data);
  }
}
