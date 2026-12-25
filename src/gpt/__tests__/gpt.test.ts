import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { decodeCheckpoint, encodeCheckpoint } from "../checkpoint";
import { TinyGPT } from "../model";
import { SeededRNG } from "../rng";
import { sampleNextToken, softmax } from "../sampling";
import { Tokenizer } from "../tokenizer";

describe("Tokenizer", () => {
  it("round-trips char tokenization cleanly", () => {
    const text = "To be, or not to be!\nThat is the question.";
    const tok = Tokenizer.trainChar(text);
    const ids = tok.encode(text);
    assert.equal(tok.decode(ids), text);
    assert.equal(tok.serialize().mode, "char");
    const restored = Tokenizer.deserialize(tok.serialize());
    assert.deepEqual(restored.encode(text), ids);
  });

  it("trains BPE merges and compresses sequences while round-tripping", () => {
    const text = "the quick brown fox jumps over the lazy dog. the quick brown fox jumps again! ".repeat(6);
    const charTok = Tokenizer.trainChar(text);
    const bpeTok = Tokenizer.trainBPE(text, charTok.vocabSize + 24);
    const charIds = charTok.encode(text);
    const bpeIds = bpeTok.encode(text);
    assert.equal(bpeTok.decode(bpeIds), text);
    assert.ok(bpeIds.length < charIds.length, `Expected BPE (${bpeIds.length}) < char (${charIds.length})`);
    const restored = Tokenizer.deserialize(bpeTok.serialize());
    assert.deepEqual(restored.encode(text), bpeIds);
  });
});

describe("TinyGPT Transformer", () => {
  it("matches analytical gradients with central finite differences across every tensor", () => {
    const model = new TinyGPT({
      vocabSize: 9,
      blockSize: 6,
      nLayer: 2,
      nHead: 2,
      nEmbd: 8,
      eps: 1e-5,
      seed: 123,
    });
    const tokens = [1, 4, 2, 7, 3];
    const targets = [4, 2, 7, 3, 5];

    model.zeroGrad();
    const loss = model.forwardBackward(tokens, targets, 1);
    assert.ok(Number.isFinite(loss) && loss > 0);

    // Note: Float32 weights need a moderate eps (~2e-3) to avoid cancellation noise
    const eps = 2e-3;
    const rng = new SeededRNG(77);

    for (const p of model.params) {
      const sampleCount = Math.min(8, p.data.length);
      for (let s = 0; s < sampleCount; s++) {
        const idx = s < p.data.length && p.data.length <= 8 ? s : rng.nextInt(p.data.length);
        const orig = p.data[idx];
        const analytic = p.grad[idx];

        p.data[idx] = orig + eps;
        const lossPlus = model.computeLoss(tokens, targets);

        p.data[idx] = orig - eps;
        const lossMinus = model.computeLoss(tokens, targets);

        p.data[idx] = orig;
        const numeric = (lossPlus - lossMinus) / (2 * eps);

        const absErr = Math.abs(analytic - numeric);
        const denom = Math.max(1e-3, Math.abs(analytic), Math.abs(numeric));
        const relErr = absErr / denom;

        // Allow slight Float32 rounding tolerance while catching any real gradient bug
        assert.ok(
          absErr < 0.015 || relErr < 0.08,
          `Gradient mismatch in ${p.name}[${idx}]: analytic=${analytic}, numeric=${numeric}, absErr=${absErr}, relErr=${relErr}`
        );
      }
    }
  });

  it("enforces strict causal masking (future tokens cannot affect earlier logits)", () => {
    const model = new TinyGPT({
      vocabSize: 12,
      blockSize: 8,
      nLayer: 2,
      nHead: 2,
      nEmbd: 16,
      eps: 1e-5,
      seed: 9,
    });
    const seqA = [1, 2, 3, 4, 5, 6];
    const seqB = [1, 2, 3, 9, 10, 11];
    const V = model.config.vocabSize;

    const logitsA = new Float32Array(model.forward(seqA));
    const logitsB = new Float32Array(model.forward(seqB));

    for (let t = 0; t < 3; t++) {
      for (let v = 0; v < V; v++) {
        const diff = Math.abs(logitsA[t * V + v] - logitsB[t * V + v]);
        assert.ok(diff < 1e-6, `Causal leak at position t=${t}, v=${v}: diff=${diff}`);
      }
    }
    // Position 3 MUST differ because token at t=3 changed
    let changed = false;
    for (let v = 0; v < V; v++) {
      if (Math.abs(logitsA[3 * V + v] - logitsB[3 * V + v]) > 1e-4) changed = true;
    }
    assert.ok(changed, "Expected logits at t=3 to change when token 3 changed.");
  });

  it("strictly lowers cross-entropy loss when overfitting a tiny sequence", () => {
    const text = "hello tiny gpt transformer! hello tiny gpt transformer!";
    const tok = Tokenizer.trainChar(text);
    const ids = tok.encode(text);
    const model = new TinyGPT({
      vocabSize: tok.vocabSize,
      blockSize: 24,
      nLayer: 2,
      nHead: 2,
      nEmbd: 16,
      eps: 1e-5,
      seed: 42,
    });

    const inputs = ids.slice(0, 20);
    const targets = ids.slice(1, 21);
    const initialLoss = model.computeLoss(inputs, targets);

    for (let step = 0; step < 80; step++) {
      model.zeroGrad();
      model.forwardBackward(inputs, targets, 1);
      model.clipGradNorm(1.0);
      model.stepAdamW(0.02, 0.9, 0.999, 1e-8, 0.0);
    }

    const finalLoss = model.computeLoss(inputs, targets);
    assert.ok(finalLoss < initialLoss * 0.2, `Expected strong drop: ${initialLoss} -> ${finalLoss}`);
  });

  it("round-trips binary checkpoints bit-exact", () => {
    const tok = Tokenizer.trainChar("abcde ");
    const model = new TinyGPT({
      vocabSize: tok.vocabSize,
      blockSize: 8,
      nLayer: 2,
      nHead: 2,
      nEmbd: 8,
      eps: 1e-5,
      seed: 55,
    });
    const seq = [0, 2, 4, 1, 3];
    const origLogits = new Float32Array(model.forward(seq));

    const encoded = encodeCheckpoint(model, tok, {
      name: "test",
      presetId: "custom",
      trainedSteps: 42,
      trainLoss: 1.23,
      valLoss: 1.45,
      createdAt: "2026-01-01T00:00:00.000Z",
    });

    const decoded = decodeCheckpoint(encoded);
    assert.equal(decoded.metadata.trainedSteps, 42);
    assert.deepEqual(decoded.tokenizer.vocab, tok.vocab);
    const restoredLogits = decoded.model.forward(seq);
    for (let i = 0; i < origLogits.length; i++) {
      assert.equal(origLogits[i], restoredLogits[i]);
    }
  });
});

describe("Sampling", () => {
  it("computes normalized softmax and greedy argmax cleanly", () => {
    const probs = softmax([1000, 1001, 999]); // numerically stable under large offset
    const sum = probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-5);
    assert.ok(probs[1] > probs[0] && probs[0] > probs[2]);

    const res = sampleNextToken([0.2, 2.5, 0.9, -1.0], ["a", "b", "c", "d"], {
      temperature: 0,
      topK: 0,
      topP: 1,
    });
    assert.equal(res.tokenId, 1);
    assert.equal(res.candidates.find((c) => c.chosen)?.token, "b");
  });

  it("respects topK and topP filtering", () => {
    const res = sampleNextToken([5, 4, 1, -2, -5], ["a", "b", "c", "d", "e"], {
      temperature: 1,
      topK: 2,
      topP: 0.95,
    });
    assert.ok(res.tokenId === 0 || res.tokenId === 1);
    const kept = res.candidates.filter((c) => c.kept);
    assert.ok(kept.length >= 1 && kept.length <= 2);
  });
});
