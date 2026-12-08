import { setImmediate } from "node:timers/promises";
import { afterEach, describe, expect, it, vi } from "vitest";
import { access } from "node:fs/promises";

// Control filesystem preflight, not the production mutex or withEnv helper.
vi.mock("node:fs/promises", () => ({
  access: vi.fn(),
  readFile: () => Promise.resolve('{"model_type":"bert"}'),
}));

vi.mock("@huggingface/transformers", () => ({
  env: {
    allowLocalModels: false,
    allowRemoteModels: true,
    localModelPath: "/original/",
  },
  AutoConfig: {
    from_pretrained: () => Promise.resolve({ model_type: "bert" }),
  },
}));

import { env } from "@huggingface/transformers";
import { loadModel } from "../src/providers/model-loading.js";

function gate() {
  let release!: () => void;
  const promise = new Promise<void>((resolve) => {
    release = resolve;
  });
  return { promise, release };
}

function globals() {
  return {
    allowLocalModels: env.allowLocalModels,
    allowRemoteModels: env.allowRemoteModels,
    localModelPath: env.localModelPath,
  };
}

const original = globals();
afterEach(() => {
  Object.assign(env, original);
  vi.mocked(access).mockReset();
});

const cases = (["cache", "local"] as const).flatMap((a) =>
  (["cache", "local"] as const).flatMap((b) =>
    (["a", "b"] as const).flatMap((first) =>
      [false, true].flatMap((rejectA) =>
        [false, true].map((rejectB) => ({ a, b, first, rejectA, rejectB })),
      ),
    ),
  ),
);

describe("model load environment lock", () => {
  it.each(cases)(
    "restores globals: a=$a b=$b first=$first rejects=$rejectA/$rejectB",
    async ({ a, b, first, rejectA, rejectB }) => {
      const second = first === "a" ? "b" : "a";
      const kinds = { a, b };
      const rejects = { a: rejectA, b: rejectB };
      const preflight = { a: gate(), b: gate() };
      const started = gate();
      const finish = gate();
      const order: string[] = [];
      const seen: Partial<Record<"a" | "b", ReturnType<typeof globals>>> = {};
      vi.mocked(access).mockImplementation(async (path) => {
        const id = String(path).replaceAll("\\", "/").includes("/a/")
          ? "a"
          : "b";
        await preflight[id].promise;
      });
      const invoke = (id: "a" | "b") =>
        loadModel(
          {
            model: kinds[id] === "cache" ? `org/${id}` : `/local/${id}/model`,
            cacheDir: `/cache-${id}`,
            offline: true,
          },
          async (options) => {
            expect(options).toEqual({ local_files_only: true });
            seen[id] = globals();
            order.push(`start:${id}`);
            if (id === first) {
              started.release();
              await finish.promise;
            }
            order.push(`end:${id}`);
            if (rejects[id]) throw new Error(`${id} failed`);
            return id;
          },
        ).then(
          (value) => value,
          (error: unknown) => error,
        );
      // Call a then b, but explicitly admit either preflight first.
      const results = { a: invoke("a"), b: invoke("b") };
      const expected = (id: "a" | "b") => ({
        allowLocalModels: true,
        allowRemoteModels: false,
        localModelPath:
          kinds[id] === "cache" ? `/cache-${id}` : original.localModelPath,
      });
      try {
        preflight[first].release();
        await started.promise;
        preflight[second].release();
        // Resolved mock preflight drains before the next event-loop turn.
        // No elapsed-time sleep and no assumption of public-call FIFO.
        await setImmediate();
        expect(order).toEqual([`start:${first}`]);
        expect(globals()).toEqual(expected(first));
      } finally {
        preflight.a.release();
        preflight.b.release();
        finish.release();
        await Promise.all(Object.values(results));
      }
      expect(order).toEqual([
        `start:${first}`,
        `end:${first}`,
        `start:${second}`,
        `end:${second}`,
      ]);
      expect(seen).toEqual({ a: expected("a"), b: expected("b") });
      for (const id of ["a", "b"] as const) {
        const result = await results[id];
        if (!rejects[id]) expect(result).toBe(id);
        else if (kinds[id] === "cache") {
          expect(result).toMatchObject({ cause: { message: `${id} failed` } });
        } else expect(result).toMatchObject({ message: `${id} failed` });
      }
      expect(globals()).toEqual(original);
      // Ordinary subsequent download and local loads must not inherit leaked
      // cache-only settings, even after either/both queued callbacks reject.
      vi.mocked(access).mockRejectedValue(new Error("not cached"));
      expect(
        await loadModel(
          { model: "org/next", cacheDir: "/download", offline: false },
          (options) => {
            expect(options).toEqual({});
            expect(globals()).toEqual({ ...original, allowLocalModels: false });
            return Promise.resolve("download");
          },
        ),
      ).toBe("download");
      expect(globals()).toEqual(original);
      vi.mocked(access).mockResolvedValue(undefined);
      expect(
        await loadModel(
          { model: "/local/next", cacheDir: "/unused", offline: true },
          (options) => {
            expect(options).toEqual({ local_files_only: true });
            expect(globals()).toEqual({
              ...original,
              allowLocalModels: true,
              allowRemoteModels: false,
            });
            return Promise.resolve("local");
          },
        ),
      ).toBe("local");
      expect(globals()).toEqual(original);
    },
  );
});
