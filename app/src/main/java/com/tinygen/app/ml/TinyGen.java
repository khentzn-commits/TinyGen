package com.tinygen.app.ml;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * TinyGen: a small text-conditioned variational autoencoder that is cheap
 * enough to train from scratch on a phone CPU.
 *
 * text  --hashed uni/bi-gram embeddings (mean pooled)--> c (E)
 * image --[x,c]--> enc(256) --> mu, logvar (Z)
 * [z,c] --> dec(256) --> dec(512) --> pixels (sigmoid)
 *
 * Training drops the caption 10% of the time, which teaches an
 * "unconditional" branch used for classifier-free guidance and negative prompts.
 * An EMA copy of every weight is kept and used for generation.
 */
public final class TinyGen {
    public static final int E = 64;
    public static final int Z = 16;
    public static final int H1 = 256;
    public static final int H2 = 512;
    private static final int MAGIC = 0x54474E32;

    public final int res;
    public final int d;
    public int steps = 0;

    private final Random rnd;
    public final Param emb;
    final Dense enc1, encMu, encLv, dec1, dec2, dec3;
    public final Param[] params;

    /** Test hook: when non-null, used instead of random noise in the sampler. */
    float[] fixedEps = null;

    // training scratch
    private final float[] xin, h, mu, lv, eps, z, din, a1, a2, o;
    private final float[] dO, dA2, dA1, dDin, dH, dXin, dMu, dLv, c, dc, xflip;
    // generation scratch
    private final float[] zz, cP, cN, cA, cB, cMix, oP, oN;

    public TinyGen(int res) {
        this(res, 7L, null);
    }

    /** src != null creates a replica that shares weights with src (for worker threads). */
    public TinyGen(int res, long seed, TinyGen src) {
        this.res = res;
        this.d = res * res * 3;
        this.rnd = new Random(seed);
        emb = new Param(Tok.TABLE * E, src == null ? null : src.emb);
        enc1 = new Dense(d + E, H1, src == null ? null : src.enc1);
        encMu = new Dense(H1, Z, src == null ? null : src.encMu);
        encLv = new Dense(H1, Z, src == null ? null : src.encLv);
        dec1 = new Dense(Z + E, H1, src == null ? null : src.dec1);
        dec2 = new Dense(H1, H2, src == null ? null : src.dec2);
        dec3 = new Dense(H2, d, src == null ? null : src.dec3);
        params = new Param[]{emb, enc1.wp, enc1.bp, encMu.wp, encMu.bp, encLv.wp, encLv.bp,
                dec1.wp, dec1.bp, dec2.wp, dec2.bp, dec3.wp, dec3.bp};
        if (src == null) {
            enc1.init(rnd, 1.414f);
            encMu.init(rnd, 0.1f);
            encLv.init(rnd, 0.1f);
            dec1.init(rnd, 1.414f);
            dec2.init(rnd, 1.414f);
            dec3.init(rnd, 0.5f);
            for (int i = 0; i < emb.n; i++) emb.w[i] = (float) (rnd.nextGaussian() * 0.5);
            for (Param p : params) System.arraycopy(p.w, 0, p.e, 0, p.n);
        }
        xin = new float[d + E];
        h = new float[H1];
        mu = new float[Z];
        lv = new float[Z];
        eps = new float[Z];
        z = new float[Z];
        din = new float[Z + E];
        a1 = new float[H1];
        a2 = new float[H2];
        o = new float[d];
        dO = new float[d];
        dA2 = new float[H2];
        dA1 = new float[H1];
        dDin = new float[Z + E];
        dH = new float[H1];
        dXin = new float[d + E];
        dMu = new float[Z];
        dLv = new float[Z];
        c = new float[E];
        dc = new float[E];
        xflip = new float[d];
        zz = new float[Z];
        cP = new float[E];
        cN = new float[E];
        cA = new float[E];
        cB = new float[E];
        cMix = new float[E];
        oP = new float[d];
        oN = new float[d];
    }

    public long parameterCount() {
        long n = 0;
        for (Param p : params) n += p.n;
        return n;
    }

    // ------------------------------------------------------------------ text

    private void embed(Prompt p, float[] out, boolean ema) {
        Arrays.fill(out, 0f);
        if (p.isEmpty()) return;
        final float[] t = ema ? emb.e : emb.w;
        final float inv = 1f / p.sumW;
        for (int k = 0; k < p.ids.length; k++) {
            final float wgt = p.w[k] * inv;
            final int base = p.ids[k] * E;
            for (int j = 0; j < E; j++) out[j] += wgt * t[base + j];
        }
    }

    private static void relu(float[] a) {
        for (int i = 0; i < a.length; i++) if (a[i] < 0f) a[i] = 0f;
    }

    private static float sigmoid(float v) {
        return 1f / (1f + (float) Math.exp(-v));
    }

    // ------------------------------------------------------------- inference

    private void decode(float[] zv, float[] cv, float[] out, boolean ema) {
        System.arraycopy(zv, 0, din, 0, Z);
        System.arraycopy(cv, 0, din, Z, E);
        dec1.forward(din, a1, ema);
        relu(a1);
        dec2.forward(a1, a2, ema);
        relu(a2);
        dec3.forward(a2, out, ema);
    }

    private int[] render(float[] zv, float[] cPos, float[] cNeg, float guidance, boolean ema) {
        decode(zv, cPos, oP, ema);
        decode(zv, cNeg, oN, ema);
        final int n = res * res;
        int[] px = new int[n];
        for (int p = 0; p < n; p++) {
            int argb = 0xFF << 24;
            for (int ch = 0; ch < 3; ch++) {
                final int i = p * 3 + ch;
                final float ov = oN[i] + guidance * (oP[i] - oN[i]);
                int v = (int) (sigmoid(ov) * 255f + 0.5f);
                if (v < 0) v = 0;
                if (v > 255) v = 255;
                argb |= v << (16 - 8 * ch);
            }
            px[p] = argb;
        }
        return px;
    }

    private void sampleZ(long seed, float temp) {
        if (fixedEps != null) {
            for (int k = 0; k < Z; k++) zz[k] = fixedEps[k] * temp;
            return;
        }
        Random r = new Random(seed);
        for (int k = 0; k < Z; k++) zz[k] = (float) (r.nextGaussian() * temp);
    }

    /**
     * Generates one image as ARGB pixels. Classifier-free guidance:
     * out = neg + guidance * (pos - neg). An empty negative prompt is the
     * unconditional branch.
     */
    public synchronized int[] generate(Prompt pos, Prompt neg, float guidance, float temp, long seed) {
        sampleZ(seed, temp);
        embed(pos, cP, true);
        embed(neg, cN, true);
        return render(zz, cP, cN, guidance, true);
    }

    /** Same latent for every frame, prompt embedding interpolated from a to b. */
    public synchronized List<int[]> morph(Prompt a, Prompt b, Prompt neg, float guidance,
                                          float temp, long seed, int frames) {
        sampleZ(seed, temp);
        embed(a, cA, true);
        embed(b, cB, true);
        embed(neg, cN, true);
        ArrayList<int[]> out = new ArrayList<>();
        for (int f = 0; f < frames; f++) {
            float t = frames <= 1 ? 0f : f / (float) (frames - 1);
            for (int j = 0; j < E; j++) cMix[j] = (1f - t) * cA[j] + t * cB[j];
            out.add(render(zz, cMix, cN, guidance, true));
        }
        return out;
    }

    // -------------------------------------------------------------- training

    private void flipInto(float[] src, float[] dst) {
        for (int y = 0; y < res; y++) {
            for (int x = 0; x < res; x++) {
                int s = (y * res + x) * 3;
                int t = (y * res + (res - 1 - x)) * 3;
                dst[t] = src[s];
                dst[t + 1] = src[s + 1];
                dst[t + 2] = src[s + 2];
            }
        }
    }

    /** Forward + backward for one sample; gradients accumulate in this replica's Params. */
    float trainSample(float[] xs, Prompt p, float beta, float dropP, boolean flip) {
        float[] x = xs;
        if (flip && rnd.nextBoolean()) {
            flipInto(xs, xflip);
            x = xflip;
        }
        Prompt useP = (dropP > 0f && rnd.nextFloat() < dropP) ? Tok.EMPTY : p;
        embed(useP, c, false);
        System.arraycopy(x, 0, xin, 0, d);
        System.arraycopy(c, 0, xin, d, E);

        enc1.forward(xin, h, false);
        relu(h);
        encMu.forward(h, mu, false);
        encLv.forward(h, lv, false);

        float kl = 0f;
        for (int k = 0; k < Z; k++) {
            if (lv[k] < -8f) lv[k] = -8f;
            else if (lv[k] > 4f) lv[k] = 4f;
            eps[k] = fixedEps != null ? fixedEps[k] : (float) rnd.nextGaussian();
            final float ev = (float) Math.exp(lv[k]);
            z[k] = mu[k] + (float) Math.sqrt(ev) * eps[k];
            kl += -0.5f * (1f + lv[k] - mu[k] * mu[k] - ev);
        }

        decode(z, c, o, false);
        float rec = 0f;
        for (int i = 0; i < d; i++) {
            final float yi = sigmoid(o[i]);
            final float diff = yi - x[i];
            rec += diff * diff;
            dO[i] = 2f * diff * yi * (1f - yi);
        }

        // decoder backward
        Arrays.fill(dA2, 0f);
        dec3.backward(a2, dO, dA2, 0);
        for (int i = 0; i < H2; i++) if (a2[i] <= 0f) dA2[i] = 0f;
        Arrays.fill(dA1, 0f);
        dec2.backward(a1, dA2, dA1, 0);
        for (int i = 0; i < H1; i++) if (a1[i] <= 0f) dA1[i] = 0f;
        Arrays.fill(dDin, 0f);
        dec1.backward(din, dA1, dDin, 0);

        // latent + KL backward
        for (int k = 0; k < Z; k++) {
            final float dz = dDin[k];
            final float ev = (float) Math.exp(lv[k]);
            final float sd = (float) Math.sqrt(ev);
            dMu[k] = dz + beta * mu[k];
            dLv[k] = dz * eps[k] * 0.5f * sd + beta * 0.5f * (ev - 1f);
        }
        Arrays.fill(dH, 0f);
        encMu.backward(h, dMu, dH, 0);
        encLv.backward(h, dLv, dH, 0);
        for (int i = 0; i < H1; i++) if (h[i] <= 0f) dH[i] = 0f;
        Arrays.fill(dXin, 0f);
        enc1.backward(xin, dH, dXin, d); // only the caption part of the input needs a gradient

        // embedding gradients
        if (!useP.isEmpty()) {
            for (int j = 0; j < E; j++) dc[j] = dDin[Z + j] + dXin[d + j];
            final float inv = 1f / useP.sumW;
            for (int k = 0; k < useP.ids.length; k++) {
                final float wgt = useP.w[k] * inv;
                final int base = useP.ids[k] * E;
                for (int j = 0; j < E; j++) emb.g[base + j] += dc[j] * wgt;
            }
        }
        return rec + beta * kl;
    }

    /** Runs samples idx[from..to) of the batch; returns the summed loss. */
    float trainSlice(List<Sample> data, int[] idx, int from, int to, float beta, float dropP, boolean flip) {
        float sum = 0f;
        for (int j = from; j < to; j++) {
            Sample s = data.get(idx[j]);
            sum += trainSample(s.x, s.prompt, beta, dropP, flip);
        }
        return sum;
    }

    /**
     * Sums replica gradients into this model, clips, and takes one Adam step
     * (also updates the EMA weights). Returns false (and changes nothing) if
     * the gradients are not finite.
     */
    boolean applyAdam(List<TinyGen> reps, float lr, int batch, float clip, float emaDecay) {
        for (TinyGen r : reps) {
            for (int pi = 0; pi < params.length; pi++) {
                final float[] a = params[pi].g;
                final float[] b = r.params[pi].g;
                for (int i = 0; i < a.length; i++) {
                    a[i] += b[i];
                    b[i] = 0f;
                }
            }
        }
        final float scale = 1f / batch;
        double sq = 0.0;
        for (Param p : params) {
            final float[] g = p.g;
            for (int i = 0; i < g.length; i++) {
                final double gi = g[i] * scale;
                sq += gi * gi;
            }
        }
        final float norm = (float) Math.sqrt(sq);
        if (Float.isNaN(norm) || Float.isInfinite(norm)) {
            for (Param p : params) Arrays.fill(p.g, 0f);
            return false;
        }
        final float cs = norm > clip ? clip / norm : 1f;
        steps++;
        final float b1 = 0.9f, b2 = 0.999f;
        final float bc1 = (float) (1.0 - Math.pow(b1, steps));
        final float bc2 = (float) (1.0 - Math.pow(b2, steps));
        final float ed = Math.min(emaDecay, (1f + steps) / (10f + steps));
        final float gs = scale * cs;
        for (Param p : params) {
            final float[] w = p.w, g = p.g, m = p.m, v = p.v, e = p.e;
            for (int i = 0; i < w.length; i++) {
                final float gi = g[i] * gs;
                final float mi = b1 * m[i] + (1f - b1) * gi;
                final float vi = b2 * v[i] + (1f - b2) * gi * gi;
                m[i] = mi;
                v[i] = vi;
                w[i] -= lr * (mi / bc1) / ((float) Math.sqrt(vi / bc2) + 1e-8f);
                e[i] = ed * e[i] + (1f - ed) * w[i];
                g[i] = 0f;
            }
        }
        return true;
    }

    // ------------------------------------------------------------ checkpoints

    public synchronized void save(File f) throws IOException {
        File tmp = new File(f.getParentFile(), f.getName() + ".tmp");
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(tmp), 1 << 16))) {
            out.writeInt(MAGIC);
            out.writeInt(res);
            out.writeInt(steps);
            for (Param p : params) {
                writeFloats(out, p.w);
                writeFloats(out, p.e);
            }
        }
        if (!tmp.renameTo(f)) {
            f.delete();
            if (!tmp.renameTo(f)) throw new IOException("Could not replace " + f);
        }
    }

    public static TinyGen load(File f) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f), 1 << 16))) {
            if (in.readInt() != MAGIC) throw new IOException("Not a TinyGen model file");
            int res = in.readInt();
            if (res < 16 || res > 96) throw new IOException("Unsupported resolution " + res);
            int steps = in.readInt();
            TinyGen m = new TinyGen(res);
            m.steps = steps;
            for (Param p : m.params) {
                readFloats(in, p.w);
                readFloats(in, p.e);
            }
            return m;
        }
    }

    private static void writeFloats(DataOutputStream out, float[] a) throws IOException {
        final int chunk = 16384;
        ByteBuffer bb = ByteBuffer.allocate(chunk * 4);
        for (int i = 0; i < a.length; i += chunk) {
            int n = Math.min(chunk, a.length - i);
            bb.clear();
            for (int k = 0; k < n; k++) bb.putFloat(a[i + k]);
            out.write(bb.array(), 0, n * 4);
        }
    }

    private static void readFloats(DataInputStream in, float[] a) throws IOException {
        final int chunk = 16384;
        byte[] buf = new byte[chunk * 4];
        ByteBuffer bb = ByteBuffer.wrap(buf);
        for (int i = 0; i < a.length; i += chunk) {
            int n = Math.min(chunk, a.length - i);
            in.readFully(buf, 0, n * 4);
            bb.clear();
            for (int k = 0; k < n; k++) a[i + k] = bb.getFloat();
        }
    }
}
