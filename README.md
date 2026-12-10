# EcoSnap

Photograph a piece of waste: EcoSnap recognizes its material and tells you which Beijing bin it goes in. The model runs on the phone itself, so no photo leaves it, and once loaded the app works in airplane mode.

**Open the app:** https://corentinpierrat.github.io/EcoSnap/

A project for the Mobile/Edge Applications course.

## What it does

1. **Take a photo** with the phone's camera, or **choose one** from its library.
2. EcoSnap keeps the centre square of the photo, scales it to 224 × 224 pixels and runs the model, which knows six materials: cardboard, glass, metal, paper, plastic and trash.
3. It shows the material, how confident the model is, the bin in English and Chinese with its colour, a short tip, and how long the model took.

Below 60 % confidence, EcoSnap says "Not sure" and gives its best guess rather than stating a wrong answer. The **Benchmark** button analyzes the current photo 20 times, decoding included, and reports the median, minimum and maximum times of the model alone, then the median total.

Beijing sorts household waste into four bins: recyclables, kitchen waste, hazardous waste and other waste. The six materials fall into two of them:

| Material | Bin | Tip |
|---|---|---|
| cardboard | Recyclable 可回收物 (blue) | Flatten the box. |
| glass | Recyclable 可回收物 (blue) | Empty and rinse it. |
| metal | Recyclable 可回收物 (blue) | Empty and rinse the can. |
| paper | Recyclable 可回收物 (blue) | Only if clean and dry. Dirty paper goes to Other waste. |
| plastic | Recyclable 可回收物 (blue) | Empty and rinse the bottle. |
| trash | Other waste 其他垃圾 (grey) | Not recyclable. |

The model only recognizes the material. The table above lives in `site/data/bins.json`, so the rules can change without touching the code.

## How it works

- **Model.** MobileNetV2, pretrained on ImageNet, retrained on [TrashNet](https://github.com/garythung/trashnet): 2,527 photos of single objects on a white background. The photos are split 70/15/15 into training, validation and test sets, stratified by class with a fixed seed, before any augmentation. Training has two phases: the new classification head alone, then the top of the network with a small learning rate. Augmentation (flips, rotations, zoom, contrast, brightness) and class weights, which make up for the small trash class, apply to the training set only.
- **Export.** The trained model becomes a TensorFlow Lite file with full integer (int8) quantization. MobileNetV2's input scaling is built into the model, so the app hands it raw RGB values from 0 to 255.
- **In the browser.** [LiteRT.js](https://github.com/google-ai-edge/LiteRT), the web version of LiteRT (the new name of TensorFlow Lite), runs the `.tflite` file on the GPU through WebGPU when the browser offers it, and on the CPU through WebAssembly otherwise, or as soon as WebGPU fails, stops answering or returns values that are not probabilities. Its files are copied into `site/vendor/litertjs/`: the app loads nothing from a CDN, not even a font.
- **Offline.** On the first visit, once the model has loaded, a service worker stores the page, the scripts, the runtime and the model. The status then reads "Works offline", and from that point the app starts without a network. On an iPhone, an app added to the Home Screen has its own storage, separate from Safari: open it once from its icon while online, and wait for "Works offline".
- **Privacy.** There is no server side. The page only requests its own files, and photos stay in the browser.

## Results

Measured once, with the exported `.tflite` files, on the 379 test photos, which played no part in training or tuning. The numbers are reported as measured, including any that miss their target.

| | Target | Measured |
|---|---|---|
| Test accuracy, int8 model (the one the app runs) | over 90 % | 85.2 % (323 of 379) |
| Test accuracy, Keras model before quantization | | 86.8 % (329 of 379) |
| Test accuracy, dynamic-range quantized model | | 85.8 % (325 of 379) |
| Model file, int8 | about 4 MB | 2.7 MB |
| Model file, float32, for comparison | | 8.9 MB |
| Parameters | | 2,265,670 |
| Demo phone, model alone, median of 20 runs | under 1 s | not measured yet |
| Demo phone, photo to answer (decoding included), median of 20 runs | under 1 s | not measured yet |
| Accelerator on the demo phone | | not measured yet |

Per-class test accuracy of the int8 model (number of test photos in brackets):

| cardboard (61) | glass (75) | metal (61) | paper (89) | plastic (73) | trash (20) |
|---|---|---|---|---|---|
| 88.5 % | 82.7 % | 91.8 % | 89.9 % | 76.7 % | 75.0 % |

Trash, the class with the fewest photos, and plastic, often taken for glass (11 of its 73 test photos), are the weakest. The confusion matrix, the training curves and all these figures are in [`training/results/`](training/results/).

## Run it on a computer

The app is a static folder. With Python 3:

    python3 -m http.server 8123 --directory site

Then open http://localhost:8123. Browsers treat `localhost` as secure, so offline mode and WebGPU work there as they do on GitHub Pages.

### Backup: serve the app from a Mac on a local network

If the published app cannot be reached, put the phone and the Mac on the same network (the same Wi-Fi, or the Mac on the phone's hotspot) and run on the Mac:

    python3 -m http.server 8123 --bind 0.0.0.0 --directory site

Then open `http://<IP of the Mac>:8123` on the phone (`ipconfig getifaddr en0` prints the IP). Over plain HTTP on a network address, browsers allow neither the service worker nor WebGPU: there is no offline mode, and the model runs on the CPU, so the status reads "Ready (CPU)".

## Retrain the model

The notebook `training/ecosnap_training.ipynb` runs the whole training on Google Colab, from download to evaluation:

1. Upload it to Colab, pick a GPU runtime (Runtime > Change runtime type > T4 GPU), then choose Runtime > Run all. It downloads TrashNet itself and asks for nothing.
2. At the end, the browser downloads `ecosnap_outputs.zip`: both models, `labels.json`, `metrics.json`, `selftest_vectors.json`, the training curves and the confusion matrix.
3. Copy `ecosnap.tflite`, `ecosnap_dynamic.tflite`, `labels.json` and `selftest_vectors.json` into `site/model/`, then change the `CACHE` name in `site/sw.js` (for example from `ecosnap-v2` to `ecosnap-v3`): installed copies keep their cached model until that name changes.

The notebook is generated from `training/ecosnap_train.py` by `python training/build_notebook.py`. The script also runs locally with Python 3.12 and the packages of `training/requirements-local.txt`. Its `--smoke` option trains on a handful of images, to check the pipeline end to end in a few seconds:

    python training/ecosnap_train.py --smoke --out training/outputs-smoke

## Tests

- `npm test`: the JavaScript modules (preprocessing, result choice, bins, benchmark, model loading with its CPU fallback, offline file list). Node 22 or later, nothing to install.
- `python -m pytest training`: the training helpers, the notebook, and the exported models' inputs and outputs (after a smoke run).
- `site/selftest.html`: runs both exported models in the browser, on WebGPU and on the CPU, and compares their outputs with those computed by TensorFlow.
- `node tools/e2e.mjs selftest` and `node tools/e2e.mjs offline`: the self-test, and a check that the app starts with the server stopped, in Safari through WebDriver. Allow remote automation in Safari's developer settings first.

## Layout

    site/       the app: exactly what GitHub Pages serves
    training/   training script, Colab notebook, their tests and the measured results
    tests/      JavaScript unit tests
    tools/      LiteRT.js copy, icon generator, browser checks

## Contributors

The project team, with their GitHub accounts:

- Corentin Pierrat ([corentinPierrat](https://github.com/corentinPierrat))
- Loris Fernandes ([Lorxys](https://github.com/Lorxys))
- Nathan Deleger ([nathandeleger](https://github.com/nathandeleger))
- Erwann Arnould ([Erwannn007](https://github.com/Erwannn007))

## Credits

- **TrashNet**, by Mindy Yang and Gary Thung (Stanford, 2016): the dataset. MIT License.
- **LiteRT.js** 2.6.0, by Google: the runtime, copied with its license into `site/vendor/litertjs/`. Apache License 2.0.
- **MobileNetV2**: Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018, with the ImageNet weights distributed by Keras.
