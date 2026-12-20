package com.tinygen.app.ml;

import java.io.File;
import java.util.*;

public class ModelCheck {
    static float lossOnce(TinyGen m, float[] x, Prompt p, float beta) {
        float l = m.trainSample(x, p, beta, 0f, false);
        for (Param q : m.params) Arrays.fill(q.g, 0f);
        return l;
    }

    static void gradCheck() {
        TinyGen m = new TinyGen(8, 3L, null);
        Random r = new Random(5);
        m.fixedEps = new float[TinyGen.Z];
        for (int i = 0; i < TinyGen.Z; i++) m.fixedEps[i] = (float) r.nextGaussian();
        float[] x = Synthetic.draw(8, 0, 0, 2);
        Prompt p = Tok.parse("red circle on blue");
        float beta = 0.1f;
        // perturb a little so biases / lv are not at trivial values
        for (Param q : m.params) for (int i = 0; i < q.n; i++) q.w[i] += (float) (r.nextGaussian() * 0.01);
        for (Param q : m.params) Arrays.fill(q.g, 0f);
        m.trainSample(x, p, beta, 0f, false);
        String[] names = {"emb", "enc1.w", "enc1.b", "encMu.w", "encMu.b", "encLv.w", "encLv.b",
                "dec1.w", "dec1.b", "dec2.w", "dec2.b", "dec3.w", "dec3.b"};
        int bad = 0, total = 0;
        float[][] snap = new float[m.params.length][];
        for (int pi = 0; pi < m.params.length; pi++) snap[pi] = m.params[pi].g.clone();
        for (int pi = 0; pi < m.params.length; pi++) {
            Param q = m.params[pi];
            float[] g = snap[pi];
            Integer[] order = new Integer[q.n];
            for (int i = 0; i < q.n; i++) order[i] = i;
            Arrays.sort(order, (a, b) -> Float.compare(Math.abs(g[b]), Math.abs(g[a])));
            for (int k = 0; k < 4; k++) {
                int i = order[k];
                float h = 5e-3f;
                float old = q.w[i];
                q.w[i] = old + h;
                float lp = lossOnce(m, x, p, beta);
                q.w[i] = old - h;
                float lm = lossOnce(m, x, p, beta);
                q.w[i] = old;
                float num = (lp - lm) / (2 * h);
                float ana = g[i];
                float rel = Math.abs(num - ana) / Math.max(1e-3f, Math.max(Math.abs(num), Math.abs(ana)));
                total++;
                boolean ok = rel < 0.06f || Math.abs(num - ana) < 2e-3f;
                if (!ok) bad++;
                System.out.printf("%-8s idx=%-6d analytic=% .5f numeric=% .5f rel=%.3f %s%n", names[pi], i, ana, num, rel, ok ? "" : "<-- MISMATCH");
            }
        }
        System.out.println("gradient check: " + (total - bad) + "/" + total + " ok");
        if (bad > 0) System.exit(2);
    }

    static float[] px(int[] argb, int res, int x, int y) {
        int c = argb[y * res + x];
        return new float[]{(c >> 16) & 255, (c >> 8) & 255, c & 255};
    }

    static String rgb(float[] c) { return String.format("(%d,%d,%d)", (int) c[0], (int) c[1], (int) c[2]); }

    static void train() throws Exception {
        final int res = 32;
        TinyGen m = new TinyGen(res);
        System.out.println("params: " + m.parameterCount());
        List<Sample> all = Synthetic.all(res);
        // hold out a few combos to test compositional generalisation
        String[] held = {"purple triangle on orange", "green diamond on yellow", "red ring on white"};
        List<Sample> train = new ArrayList<>();
        for (Sample s : all) { boolean h = false; for (String k : held) if (s.caption.equals(k)) h = true; if (!h) train.add(s); }
        System.out.println("train samples: " + train.size() + " (held out " + (all.size() - train.size()) + ")");
        int threads = Math.min(4, Runtime.getRuntime().availableProcessors());
        System.out.println("threads: " + threads);
        Trainer.Config cfg = new Trainer.Config(Integer.getInteger("steps", 600), 16, 2e-3f, Float.parseFloat(System.getProperty("beta","0.05")), false, threads, 0.1f);
        Trainer tr = new Trainer(m, train, cfg);
        long t0 = System.nanoTime();
        boolean ok = tr.run(() -> false, (s, l, sps) -> { if (s % 100 == 0) System.out.printf("step %d loss %.2f  %.0f samples/s%n", s, l, sps); }, () -> {});
        System.out.printf("trained ok=%s in %.1fs%n", ok, (System.nanoTime() - t0) / 1e9);
        if (!ok) System.exit(3);

        // save / load round trip
        File f = File.createTempFile("tgtest", ".tgm");
        m.save(f);
        TinyGen m2 = TinyGen.load(f);
        int[] a = m.generate(Tok.parse("red circle on blue"), Tok.EMPTY, 2f, 0.3f, 1L);
        int[] b = m2.generate(Tok.parse("red circle on blue"), Tok.EMPTY, 2f, 0.3f, 1L);
        System.out.println("save/load identical output: " + Arrays.equals(a, b) + " (file " + f.length() / 1024 + " KB)");

        String[] tests = {"red circle on blue", "yellow square on black", "purple triangle on orange", "green diamond on yellow", "red ring on white"};
        for (String t : tests) {
            int[] img = m2.generate(Tok.parse(t), Tok.EMPTY, 2.5f, 0.3f, 42L);
            System.out.println(String.format("%-28s center=%s corner=%s", t, rgb(px(img, res, res / 2, res / 2)), rgb(px(img, res, 1, 1))));
        }
        // negative prompt + weights + morph just must run
        m2.generate(Tok.parse("red:1.5 circle on blue"), Tok.parse("green"), 3f, 0.8f, 7L);
        List<int[]> frames = m2.morph(Tok.parse("red circle on blue"), Tok.parse("blue square on red"), Tok.EMPTY, 2.5f, 0.3f, 3L, 5);
        System.out.println("morph frames: " + frames.size() + ", mid center=" + rgb(px(frames.get(2), res, res / 2, res / 2)));
    }

    public static void main(String[] args) throws Exception {
        if (System.getProperty("nogc") == null) gradCheck();
        train();
    }
}
