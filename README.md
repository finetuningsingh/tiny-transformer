# Tiny Transformer

**[Open the interactive walkthrough](https://finetuningsingh.github.io/tiny-transformer/)**

What word comes after **“the dog bit”**? Follow one prediction through a tiny decoder-only transformer. The browser computes the entire forward pass as you open the page. Each of the 16 scenes shows the numbers behind one part of it.

Use **Next** and **Prev** or the arrow keys. Click a dot to jump to a scene. **Play** advances automatically, and **Reset** starts over. Open the study notes to see which values to compare.

## Try following one row

1. In **Attention head**, find the row for “bit”. After the causal mask and softmax, the weights on “the”, “dog” and “bit” are about `[0.342, 0.375, 0.283]`. Compare that row to the first one, where only “the” is visible.
2. Follow the weighted values through the two residual additions. The final row becomes approximately `[1.367, 0.375, 0.941, 0.434]`.
3. At the output, the model scores each vocabulary entry, masks the padding token, and applies softmax. **“the”** leads at **35.4%**. This probability comes from hand-picked weights and says little about ordinary English.

The example uses one layer, one attention head, four features, eight vocabulary entries and a fixed prompt. It includes rotary position embeddings, a causal mask and a feed-forward network with ReLU. It omits normalization and the output projection after attention. The labels on the four features help explain these particular weights.

## Run locally

Use a recent browser and Python 3. From this directory, run the following command and open [localhost](http://127.0.0.1:8000/).

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

The browser loads JavaScript modules over HTTP, so opening `index.html` directly can fail. The page uses local assets only. No build step, account, API key or model download is needed.

## Check the calculation

```sh
python3 verify_trace.py
```

This independent Python implementation checks the tensor shapes, causal mask, attention sums, ReLU, padding and final probabilities. It uses its own copy of the constants. To inspect the browser calculation, open the developer console and evaluate `window.TOY_DECODER_TRACE.A[2]` or `window.TOY_DECODER_TRACE.ranking`.

- [Weights and vocabulary](toy-decoder-data.js) define the example.
- [Forward pass](toy-decoder-math.js) computes the tensors.
- [Scenes](toy-decoder-scenes.js) hold the explanations and rounded examples.
- [Renderer](app.js) draws the diagrams and handles navigation.

If you change the weights, update the Python constants and the worked examples too.

## License

[MIT](LICENSE)
