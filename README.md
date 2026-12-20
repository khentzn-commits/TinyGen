# TinyGen

An Android app that **trains a small text-to-image model on your phone** and generates images from prompts, fully offline.

## Get the APK (free, no Android Studio)

1. Create a new empty repository on github.com.
2. Upload this whole folder to it, keeping the structure. On a computer, drag the unzipped folder into the
   repository's "Upload files" page. Make sure the hidden `.github` folder is included; if it is not, use
   "Add file > Create new file", name it `.github/workflows/build.yml` and paste in the file's contents.
3. Open the **Actions** tab. The **Build APK** workflow runs on every push (or press "Run workflow").
   It takes about 5-8 minutes.
4. Open the finished run, download the **TinyGen-apk** artifact, unzip it and install the `.apk` on your phone
   (allow "install unknown apps" for your browser or file manager when asked).

Prefer Android Studio? Open this folder as a project and run the `app` configuration.

## Using it

1. **Train tab:** press *Start training*. The built-in "colour shape on colour" dataset trains in a few minutes.
2. **Create tab:** try `red circle on blue`, `purple triangle on orange`, `yellow square on black`.
3. **Data tab:** add your own pictures with short captions, then train again. Mixing in the built-in set
   is optional.

## How it works (and why it is efficient)

| Piece | What it does |
|---|---|
| Hashed uni/bi-gram text encoder | No vocabulary file; word order is captured by hashed word pairs; ~260k parameters |
| Conditional VAE, 2.8M parameters (32x32) | Small enough to train from scratch on a mid-range phone CPU |
| Data-parallel training | Worker threads share weights, keep private gradients, one Adam step per batch |
| Adam, warmup + cosine LR, gradient clipping | Stable short training runs |
| EMA weights | Generation uses a smoothed copy of the weights for cleaner results |
| Caption dropout (10%) | Teaches an unconditional branch, enabling classifier-free guidance |
| Prompt strength, negative prompts | `out = negative + strength * (prompt - negative)` |
| Prompt weights | `red:1.5 circle on blue` |
| Morph | Same seed, prompt embedding blended from one prompt to another |
| Checkpoints | Autosave every 250 steps, export/import of the model file |

## Honest expectations

This is a tiny model, not Stable Diffusion. At 32x32 or 48x48 pixels it learns *your* dataset: simple shapes and
colours work very well and recombine unseen combinations (tested: it draws combinations it never saw in training).
Photos of a single consistent subject give soft, low-resolution results. Training only runs while the app is open.

## Limits you can change

- `TinyGen.java`: layer sizes (`H1`, `H2`, `Z`, `E`).
- Resolution is chosen when you create a new model (32 or 48).

## Model self-test (optional, needs only a JDK)

`tools/ModelCheck.java` runs a numerical gradient check on the backprop and a short training run, then prints
what the model draws for a few prompts (including combinations held out of training):

```
mkdir out && javac -d out app/src/main/java/com/tinygen/app/ml/*.java tools/ModelCheck.java
java -Dbeta=1.0 -Dsteps=2500 -cp out com.tinygen.app.ml.ModelCheck
```
