package com.tinygen.app.ml;

/** One training example: HWC float pixels in [0,1] plus its caption. */
public final class Sample {
    public final float[] x;
    public final Prompt prompt;
    public final String caption;

    public Sample(float[] x, Prompt prompt, String caption) {
        this.x = x;
        this.prompt = prompt;
        this.caption = caption;
    }
}
