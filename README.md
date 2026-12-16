# EcoSnap

Photograph a piece of waste: EcoSnap tells you which Beijing bin it goes in. The model runs on the phone itself, so no photo leaves it, and once loaded the app works in airplane mode.

**Open the app:** https://corentinpierrat.github.io/EcoSnap/

A project for the Mobile/Edge Applications course.

## What it does

1. **Take a photo** with the phone's camera, or **choose one** from its library.
2. EcoSnap keeps the centre square of the photo, scales it to 224 × 224 pixels and runs the model, which gives a probability to each of six materials: cardboard, glass, metal, paper, plastic and trash.
3. It adds up the materials that go in the same bin and names the bin, in Chinese and in English, on a screen that takes the bin's colour. A bar under the name shows how sure it is. The material itself is not shown. It also shows the photo as the model saw it, and how long the model took.

EcoSnap names Recyclable when that bin holds at least 85 % of the answer, and Other waste from 50 %. In between it says "Not sure" and shows how the two bins share the answer, rather than naming one. The bars differ because five of the six materials are recyclable: their share adds up fast, even on an object the model does not know. The **Benchmark** button analyzes the current photo 20 times, decoding included, and reports the median, minimum and maximum times of the model alone, then the median total.

Beijing sorts household waste into four bins: recyclables, kitchen waste, hazardous waste and other waste. The six materials fall into two of them:

| Material | Bin |
|---|---|
| cardboard | Recyclable 可回收物 (blue) |
| glass | Recyclable 可回收物 (blue) |
| metal | Recyclable 可回收物 (blue) |
| paper | Recyclable 可回收物 (blue) |
| plastic | Recyclable 可回收物 (blue) |
| trash | Other waste 其他垃圾 (grey) |

None of the six materials is kitchen waste or hazardous waste, so EcoSnap never answers those two bins, and its screen says so. The table above lives in `site/data/bins.json`, so the rules can change without touching the code.

## How it works

- **Model.** MobileNetV2, pretrained on ImageNet, retrained on two sets of photos:
  - [TrashNet](https://github.com/garythung/trashnet): 2,527 photos of single objects on a white board, split 70/15/15 into training, validation and test sets, stratified by class with a fixed seed, before any augmentation;
  - [garbage4-40](https://www.modelscope.cn/datasets/jhcoco/garbage4-40): photos of household waste, most of them taken in homes (on tables, on floors, in hands), the others product pictures. EcoSnap uses the 16 of its 40 classes that are one of the six materials. Nine in ten photos of the archive's test folder are copies of files in its training folder, so the script pools the three folders, drops the copies (4,745 photos remain of 5,529) and splits them 70/15/15 again, by class, with look-alike photos kept on the same side.

  Each training batch is half TrashNet photos, half household photos. Training has two phases: the new classification head alone, then the whole network with a learning rate that decays to almost nothing. Class weights make up for the rarer classes.
- **Off the white board.** Trained on TrashNet alone, the model had learned the white board along with the objects (see the results below). So during training, one TrashNet photo in two leaves its board: [U²-Net](https://github.com/xuebinqin/U-2-Net) cuts the object out, and the object is pasted at a random size and angle, with a soft shadow, on one of 4,935 textures of the [Describable Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/). A photo filled by its material, like most cardboard photos, has no object to cut out: a four-sided piece of the photo is pasted instead, which also happens now and then to the other photos. The other TrashNet photo in two stays as it is, and household photos keep their own background. Flips, rotations, zoom and colour changes apply to every training photo. Validation and test photos are left as they are, apart from the pasted copies measured below.
- **Export.** The trained model becomes a TensorFlow Lite file with full integer (int8) quantization. MobileNetV2's input scaling is built into the model, so the app hands it raw RGB values from 0 to 255.
- **In the browser.** [LiteRT.js](https://github.com/google-ai-edge/LiteRT), the web version of LiteRT (the new name of TensorFlow Lite), runs the `.tflite` file on the GPU through WebGPU when the browser offers it, and on the CPU through WebAssembly otherwise, or as soon as WebGPU fails, stops answering or returns values that are not probabilities. Its files are copied into `site/vendor/litertjs/`: the app loads nothing from a CDN. Its two fonts are files of the site too, in `site/fonts/`.
- **Offline.** On the first visit, once the model has loaded, a service worker stores the page, the scripts, the runtime and the model. The status then reads "Works offline", and from that point the app starts without a network. When a new version is published, an open app downloads it in the background, then reloads by itself to show it; it waits if a photo is being taken or an answer is on screen. On an iPhone, an app added to the Home Screen has its own storage, separate from Safari: open it once from its icon while online, and wait for "Works offline".
- **Privacy.** There is no server side. The page only requests its own files, and photos stay in the browser.

## Results

Measured with the exported `.tflite` files, on test photos that played no part in training. Every choice (which training run to keep, the 60 % "Not sure" threshold of these tables) was made on separate validation photos. The numbers are reported as measured, including any that miss their target.

| | Target | Measured |
|---|---|---|
| TrashNet test accuracy, int8 model (the one the app runs) | over 90 % | 86.0 % (326 of 379) |
| TrashNet test accuracy, Keras model before quantization | | 88.4 % (335 of 379) |
| TrashNet test accuracy, dynamic-range quantized model | | 88.1 % (334 of 379) |
| Model file, int8 | about 4 MB | 2.7 MB |
| Model file, float32, for comparison | | 8.9 MB |
| Parameters | | 2,265,670 |
| Demo phone, model alone, median of 20 runs | under 1 s | not measured yet |
| Demo phone, photo to answer (decoding included), median of 20 runs | under 1 s | not measured yet |
| Accelerator on the demo phone | | not measured yet |

Per-class TrashNet test accuracy of the int8 model (number of test photos in brackets):

| cardboard (61) | glass (75) | metal (61) | paper (89) | plastic (73) | trash (20) |
|---|---|---|---|---|---|
| 88.5 % | 80.0 % | 93.4 % | 95.5 % | 79.5 % | 60.0 % |

Trash, the class with the fewest photos, is the weakest (12 of its 20 test photos), followed by plastic, often taken for glass (10 of its 73), and glass, taken for metal (8 of its 75).

### Off the white board

The first model was trained on TrashNet alone: it was right on a white board and mostly wrong anywhere else, which is what this version set out to fix. The table compares the two models, both as int8 files, on the same test photos. The right bin is the bin of the model's first choice: Other waste for trash, Recyclable for the five other materials.

These tables were measured when the app named the material of the model's first choice, then its bin, and said "Not sure" when that material was under 60 %. The app now names only the bin: it adds up the materials of each bin, names Recyclable from a share of 85 % and Other waste from 50 % (`sureFrom` in `site/data/bins.json`), and says "Not sure" in between. The tables have not been measured again with this rule.

The rule was only compared on the TrashNet test set (379 photos on their white board, 20 of them other waste), by running the app's own code in Chrome on each photo. The training script does not compute this yet.

| Rule | Right bin | "Not sure" | Wrong bin | Other waste named Recyclable |
|---|---|---|---|---|
| First-choice material, 60 % (the tables of this section) | 315 (83.1 %) | 58 (15.3 %) | 6 (1.6 %) | 5 of 20 |
| Bin share, 60 % for both bins | 364 (96.0 %) | 6 (1.6 %) | 9 (2.4 %) | 8 of 20 |
| Bin share, 85 % for Recyclable and 50 % for Other waste (the app) | 349 (92.1 %) | 25 (6.6 %) | 5 (1.3 %) | 3 of 20 |

One bar for both bins answers most often, and nearly always "Recyclable": it gave that answer to 8 of the 20 other-waste photos. The two bars were picked for the fewest such mistakes. They were picked while looking at the validation and the test photos together (the validation photos alone give the same pair), so the last line is somewhat favourable, and 20 photos of other waste is a small sample. Nothing measures yet how the rule behaves off the white board.

| Test photos | Photos | Right material, before | now | Right bin, before | now |
|---|---|---|---|---|---|
| TrashNet test set, on its white board | 379 | 84.7 % | 86.0 % | 96.3 % | 96.0 % |
| TrashNet test objects that cut out cleanly, pasted on textures the training never saw | 283 | 59.7 % | 72.8 % | 88.3 % | 91.5 % |
| Household photos (garbage4-40), test part | 710 | 45.9 % | 90.0 % | 71.7 % | 96.2 % |
| Bower: phone photos of packaging in Nordic homes, a source never trained on | 502 | 41.8 % | 41.4 % | 88.6 % | 97.6 % |
| RealWaste: waste photographed at a landfill, a source never trained on | 390 | 32.1 % | 51.5 % | 49.0 % | 74.9 % |

Below 60 % confidence the app said "Not sure" instead of naming a material. The same photos, counted as the app answered them then:

| Test photos | "Not sure", before | now | Wrong material named, before | now |
|---|---|---|---|---|
| TrashNet test set | 5.0 % | 15.3 % | 12.1 % | 6.3 % |
| TrashNet objects on textures | 19.8 % | 32.2 % | 26.5 % | 8.8 % |
| Household photos | 24.4 % | 15.5 % | 36.2 % | 3.5 % |
| Bower | 24.5 % | 46.4 % | 41.6 % | 26.9 % |
| RealWaste | 20.3 % | 49.2 % | 55.4 % | 18.2 % |

How to read these figures:

- **Household photos.** The material is right nine times in ten, against less than one in two before, and the app named a wrong material on 3.5 % of these photos instead of 36.2 %. They come from the same collection as the household photos used for training (other photos, with look-alikes kept on the same side), so the figure holds for that kind of photo, not for every kitchen.
- **White board.** The same level as before: five more photos right out of 379 is too small a difference to count as a gain, trash went down from 15 to 12 of its 20 photos, and the 90 % target is still missed.
- **Sources never trained on.** The material is right about one time in two on RealWaste, and four times in ten on Bower, as before. Bower's largest class is "cardboard / paper packaging" (204 of its 502 photos), counted here as cardboard: the model calls it paper 108 times and plastic 39 times. Paper and cardboard go in the same bin, which is why the bin is right far more often than the material. Bower has no trash photo, so its bin figure only says how rarely a recyclable is sent to Other waste.
- **"Not sure".** With the rule on the material, the app said it about half of the time on photos unlike anything the model was trained on (Bower, RealWaste), and three times as often as before on the white board. In exchange, it named a wrong material less often on every set.

The previous model's figures come from `--evaluate` on its `.tflite` file (its TrashNet accuracy was 85.2 % on Colab, where it was trained, and is 84.7 % on the Mac used here). The current model was trained on that Mac (Apple M5, CPU only) in 21 minutes, photos already downloaded. All these figures, the confusion matrices and the training curves are in [`training/results/`](training/results/): `metrics.json` is written by the training run, `evaluation.json` and `evaluation_previous_model.json` by `--evaluate` on the current and on the previous model (the "Not sure" counts are in these two).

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

1. Upload it to Colab, pick a GPU runtime (Runtime > Change runtime type > T4 GPU), then choose Runtime > Run all. It downloads its photos itself (about 1.6 GB) and asks for nothing.
2. At the end, the browser downloads `ecosnap_outputs.zip`: both models, `labels.json`, `metrics.json`, `selftest_vectors.json`, the training curves and the confusion matrices.
3. Copy `ecosnap.tflite`, `ecosnap_dynamic.tflite`, `labels.json` and `selftest_vectors.json` into `site/model/`, then change the `CACHE` name in `site/sw.js` (for example from `ecosnap-v7` to `ecosnap-v8`): installed copies keep their cached files until that name changes, and the new name is what makes them download the new version and reload.

The model in `site/model/` was trained with the same script on a Mac, not on Colab: this version of the notebook has not been run there yet, so its duration on Colab is not known.

The notebook is generated from `training/ecosnap_train.py` by `python training/build_notebook.py`. The script also runs locally with Python 3.12 and the packages of `training/requirements-local.txt`. A download that was cut resumes where it stopped on the next run. Two options:

    python training/ecosnap_train.py --smoke --out training/outputs-smoke
    python training/ecosnap_train.py --evaluate site/model/ecosnap.tflite --out training/outputs-evaluation

`--smoke` trains on a handful of images, to check the pipeline end to end in half a minute. `--evaluate` trains nothing: it measures a `.tflite` file on every test set, which is how the previous model's figures above were obtained.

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

- **TrashNet**, by Mindy Yang and Gary Thung (Stanford, 2016): training, validation and test photos. MIT License.
- **garbage4-40**, published by jhcoco on ModelScope: household photos in the 40 classes of the Huawei Cloud 2019 garbage sorting challenge, for training, validation and test. Apache License 2.0.
- **Describable Textures Dataset**, by Cimpoi et al. (Oxford, CVPR 2014): the backgrounds pasted behind TrashNet objects. For research purposes.
- **U²-Net**, by Qin et al. (Pattern Recognition, 2020), in the small ONNX version distributed with [rembg](https://github.com/danielgatis/rembg): cuts the objects out, during training only. Apache License 2.0.
- **Bower waste annotations**, by Bower: phone photos of packaging, used for measurement only. MIT License.
- **RealWaste**, by Single, Iranmanesh and Raad (2023): landfill photos, used for measurement only. CC BY 4.0.
- **LiteRT.js** 2.6.0, by Google: the runtime, copied with its license into `site/vendor/litertjs/`. Apache License 2.0.
- **Archivo**, by Omnibus-Type: the app's typeface. SIL Open Font License 1.1.
- **Noto Sans SC**, by Adobe and Google: the bin names in Chinese, in a file cut down to the twelve characters they use. SIL Open Font License 1.1. Both font licenses are in `site/fonts/OFL.txt`.
- **MobileNetV2**: Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018, with the ImageNet weights distributed by Keras.
