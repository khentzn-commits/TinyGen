package com.tinygen.app.ml;

import java.util.ArrayList;
import java.util.Locale;

/**
 * Tokenizer-free text encoder front end: words and word pairs are hashed into
 * a fixed table (no vocabulary file, no out-of-vocabulary words).
 * Supports prompt weights, e.g. "red:1.5 circle on blue".
 */
public final class Tok {
    public static final int UNI = 2048;
    public static final int TABLE = 4096;
    public static final Prompt EMPTY = new Prompt(new int[0], new float[0]);

    private Tok() {}

    static int hash(String s) {
        int h = 0x811C9DC5;
        for (int i = 0; i < s.length(); i++) {
            h ^= s.charAt(i);
            h *= 16777619;
        }
        return h & 0x7fffffff;
    }

    public static Prompt parse(String text) {
        ArrayList<String> words = new ArrayList<>();
        ArrayList<Float> ws = new ArrayList<>();
        if (text != null) {
            for (String raw : text.toLowerCase(Locale.ROOT).split("[\\s,;]+")) {
                if (raw.isEmpty()) continue;
                String token = raw;
                float w = 1f;
                int ci = raw.lastIndexOf(':');
                if (ci > 0 && ci < raw.length() - 1) {
                    try {
                        float num = Float.parseFloat(raw.substring(ci + 1));
                        if (!Float.isNaN(num) && !Float.isInfinite(num)) {
                            w = Math.max(0.1f, Math.min(3f, num));
                            token = raw.substring(0, ci);
                        }
                    } catch (NumberFormatException ignored) {
                    }
                }
                StringBuilder sb = new StringBuilder();
                for (int i = 0; i < token.length(); i++) {
                    char ch = token.charAt(i);
                    if (Character.isLetterOrDigit(ch)) sb.append(ch);
                }
                if (sb.length() == 0) continue;
                words.add(sb.toString());
                ws.add(w);
            }
        }
        int n = words.size();
        if (n == 0) return EMPTY;
        int total = n + (n - 1);
        int[] ids = new int[total];
        float[] wt = new float[total];
        int k = 0;
        for (int i = 0; i < n; i++) {
            ids[k] = hash(words.get(i)) % UNI;
            wt[k++] = ws.get(i);
            if (i > 0) {
                ids[k] = UNI + hash(words.get(i - 1) + " " + words.get(i)) % UNI;
                wt[k++] = 0.25f * (ws.get(i - 1) + ws.get(i));
            }
        }
        return new Prompt(ids, wt);
    }
}
