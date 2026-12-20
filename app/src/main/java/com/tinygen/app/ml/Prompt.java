package com.tinygen.app.ml;

/** A tokenized prompt: hashed unigram/bigram ids with weights. */
public final class Prompt {
    public final int[] ids;
    public final float[] w;
    public final float sumW;

    public Prompt(int[] ids, float[] w) {
        this.ids = ids;
        this.w = w;
        float s = 0f;
        for (float v : w) s += v;
        this.sumW = s;
    }

    public boolean isEmpty() {
        return ids.length == 0;
    }
}
