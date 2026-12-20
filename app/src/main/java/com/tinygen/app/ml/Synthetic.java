package com.tinygen.app.ml;

import java.util.ArrayList;
import java.util.List;

/**
 * Built-in starter dataset: "<color> <shape> on <color>" drawn procedurally.
 * Lets you train and try prompts immediately, without importing any images.
 */
public final class Synthetic {
    public static final String[] COLOR_NAMES = {"red", "green", "blue", "yellow", "purple", "orange", "white", "black"};
    private static final float[][] COLORS = {
            {0.90f, 0.12f, 0.12f}, {0.10f, 0.70f, 0.20f}, {0.12f, 0.25f, 0.90f}, {0.97f, 0.88f, 0.10f},
            {0.60f, 0.15f, 0.75f}, {0.98f, 0.55f, 0.08f}, {0.97f, 0.97f, 0.97f}, {0.05f, 0.05f, 0.07f}};
    public static final String[] SHAPES = {"circle", "square", "triangle", "diamond", "ring"};

    private Synthetic() {}

    private static boolean inside(int shape, float u, float v) {
        switch (shape) {
            case 0: return u * u + v * v < 0.30f;
            case 1: return Math.abs(u) < 0.5f && Math.abs(v) < 0.5f;
            case 2: return v > -0.55f && v < 0.55f && Math.abs(u) < (v + 0.55f) * 0.5f;
            case 3: return Math.abs(u) + Math.abs(v) < 0.68f;
            default: {
                float r2 = u * u + v * v;
                return r2 > 0.12f && r2 < 0.36f;
            }
        }
    }

    public static float[] draw(int res, int shape, int fg, int bg) {
        float[] x = new float[res * res * 3];
        for (int py = 0; py < res; py++) {
            for (int px = 0; px < res; px++) {
                float u = ((px + 0.5f) / res) * 2f - 1f;
                float v = ((py + 0.5f) / res) * 2f - 1f;
                float[] col = inside(shape, u, v) ? COLORS[fg] : COLORS[bg];
                int i = (py * res + px) * 3;
                x[i] = col[0];
                x[i + 1] = col[1];
                x[i + 2] = col[2];
            }
        }
        return x;
    }

    public static List<Sample> all(int res) {
        ArrayList<Sample> out = new ArrayList<>();
        for (int s = 0; s < SHAPES.length; s++) {
            for (int fg = 0; fg < COLORS.length; fg++) {
                for (int bg = 0; bg < COLORS.length; bg++) {
                    if (fg == bg) continue;
                    String cap = COLOR_NAMES[fg] + " " + SHAPES[s] + " on " + COLOR_NAMES[bg];
                    out.add(new Sample(draw(res, s, fg, bg), Tok.parse(cap), cap));
                }
            }
        }
        return out;
    }
}
