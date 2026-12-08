# 🔍 Surface anomaly detection: find defects after seeing only good parts

A factory has thousands of good parts and almost no broken ones, and broken parts break in new ways every time. So you cannot teach a model "this is a defect". This project does the opposite: **a neural network looks only at good surfaces and learns what "normal" looks like. Where it cannot redraw the image correctly, something is wrong.**

![Where each method sees the defect](docs/heatmaps.png)

*Left of each triple: the damaged surface (red outline = the real defect). Then the anomaly map of PCA and of the autoencoder. Orange or brighter = alarm. These are the first test example of each type, not the best ones.*

---

## 📊 Results

Three surfaces (metal, fabric, concrete), a separate model for each. **1000 test images each** (400 good, 600 damaged), never seen in training or when choosing the settings. The score is the **AUROC**: 1.0 is perfect, 0.5 is tossing a coin. The interval is a 95% bootstrap interval.

| Image level: good or damaged? | Metal | Fabric | Concrete | Average |
|---|---|---|---|---|
| Mean image (simplest idea) | 0.835 | 0.875 | 0.661 | 0.790 |
| **PCA** (classic linear method) | **0.938** [0.923, 0.952] | 0.997 [0.994, 0.999] | **0.922** [0.905, 0.936] | **0.952** |
| **Convolutional autoencoder** | 0.909 [0.892, 0.927] | **1.000** [1.000, 1.000] | 0.896 [0.875, 0.916] | 0.935 |

![AUROC by defect type](docs/auroc_by_defect.png)

**What it says (honestly)**
- **The neural network does NOT beat the classic linear method here.** On metal and concrete PCA is better, and the difference is clear (−0.03 and −0.025 for the network, with intervals that stay below zero). On fabric the network is perfect, a tiny but real gain (+0.003). Result: **both are far better than the naive method**, and a simple linear method is a very strong opponent on this kind of data.
- **Why the naive method fails** on the structural defect ("patch": a blob where the surface has the wrong structure but the same brightness): 0.5, a coin toss. Brightness alone cannot see it. The two real methods find it (0.81 to 1.00).
- **Hard cases:** stains on concrete (AUROC 0.59 for the network, 0.71 for PCA): they are as faint as the natural blotches of the concrete. Nobody finds them.
- **In practice** (alarm threshold chosen so that 5% of good validation images raise a false alarm): on the test set the network raised 7% false alarms on metal, 8% on fabric and 2% on concrete, because the threshold set on a small validation sample is not exact. It caught 93% of scratches on metal, 62% of stains and 49% of patches. All numbers are in `docs/results.json`.
- **Pixel level** (does the map point at the right place?): AUROC 0.91 (metal), 0.995 (fabric), 0.91 (concrete) for the network.

**How I got a network that works.** My first network was worse than PCA: it rebuilt the defects too (stain detection at chance level). A defect is a local thing, and a network whose bottleneck is local can copy it. The fix was a **global bottleneck**: the whole image is squeezed into 128 numbers, so the network can only draw what a normal surface looks like. Number of epochs, size of the code and the amount of training images were chosen on a validation set, not on the test set.

---

## 🧠 How it works

- **Data** (`synth.py`): I generate the images (64×64, grey) with a seeded random generator: brushed metal (horizontal streaks), woven fabric, blotchy concrete. Defects: scratch, stain, hole, and **patch** (the surface structure changes, the brightness does not: metal streaks turn vertical, the fabric weave shifts half a period, the concrete grain becomes finer). Each defect comes with its exact mask, so the pixel-level test is exact. No dataset is downloaded.
- **Methods** (`detectors.py`), all trained on 3000 good images only: *Mean image*, *PCA* (64 components), and the *convolutional autoencoder* (3 convolution layers, a code of 128 numbers for the whole image, 3 transposed-convolution layers; PyTorch). Each one rebuilds a good image; the squared difference, lightly blurred, is the **anomaly map**; the strongest spot is the **score** of the image.
- **Evaluation** (`evaluate.py`): AUROC overall and per defect type, pixel AUROC, alarm threshold from validation images, bootstrap intervals with the **same** re-drawn images for every method (paired comparison).
- **Inspection** (`detect.py`, `gui.py`): check any picture file, or try a small window with good and damaged samples.

---

## 📂 Project Structure

- **surface_anomaly/** – data generator, detectors, training, evaluation, pictures, inspection, window
- **models/** – the 3 trained autoencoders (about 4.5 MB each) and their training curves
- **docs/** – `results.json` (all numbers), `heatmaps.png`, `auroc_by_defect.png`
- **tests/** – 14 automated tests (generator, detectors on cases with a known answer, statistics, inspection, window)

---

## 💡 How to Run

```bash
git clone <this repository>
cd Surface_Anomaly_Detection
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy scikit-learn matplotlib pillow scipy

python -m surface_anomaly evaluate                       # all the numbers above (uses the trained models in models/)
python -m surface_anomaly inspect my.png --texture metal # check one picture
python -m surface_anomaly gui                            # small window to try it
python -m surface_anomaly train                          # retrain (about 6 minutes per surface)
python -m unittest discover -s tests -v
```

---

## ⚠️ Limits

- **The images are synthetic.** They are easier than real factory photos (no light changes, no dirt, no perspective, grey only, 64×64). The numbers show how the methods compare on this data, **not** how they would do in a real factory. A real test would use a public set of industrial images (for example MVTec AD).
- **One model per surface**, trained on 3000 good images of that surface. A real line has fewer good images and more variation.
- **PCA wins on two of three surfaces.** I tried one family of networks and did not tune it much; a different design or training could close the gap. The honest summary is "a classic method is a strong baseline", not "the network is useless".
- The alarm threshold comes from 300 good validation images, so the false alarm rate on new images is only roughly 5% (here 2% to 8%).
- Defects are inserted one per image, at random places, with random strength.

---

## 📌 Possible next steps

1. Test on real industrial images (MVTec AD) and compare with models trained on features of a pre-trained network
2. Try a different network (for example a variational autoencoder, or a loss that compares local structure)
3. Calibrate the alarm threshold better (more validation images, or a statistical method)

---

## 📬 Contact & Collaboration

For questions, suggestions, or collaborations on this or **other larger projects**, feel free to reach out:

📧 **luca.linari@gmail.com**
