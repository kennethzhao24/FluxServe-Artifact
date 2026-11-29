### Diffusion-Gemma (TP=EP=1)

```bash
fluxserve launch \
  --model google/diffusiongemma-26B-A4B-it \
  --host 127.0.0.1 \
  --port 8000 \
  --tp-size 1 \
  --dp-size 1 \
  --ep-size 1 \
  --gpu-memory-utilization 0.8 \
  --max-num-seqs 4 \
  --max-model-len 8192 \
  --block-length 256 \
  --canvas-length 256 \
  --page-size 256 \
  --attention-backend flashinfer \
  --kv-cache-layout paged \
  --scheduler-policy default \
  --use-decode-cuda-graph
```

### Configuration Notes

- Diffusion-Gemma currently only supports Flashinfer backend.


### Thinking and the reasoning parser

A chat request turns the model's thinking on with `"chat_template_kwargs": {"enable_thinking": true}`. The model then
writes its thinking as a channel before the answer (`<|channel>thought ... <channel|>answer`). The two channel markers
are special tokens, which the server leaves out of the text, so without a parser the answer follows the thinking in
`message.content` with nothing between them.

`--reasoning-parser gemma4` on the launch line splits the two, with the field names and the rules of vLLM's parser of
the same name: `/v1/chat/completions` returns the thinking as `message.reasoning` and the answer as `message.content`,
and a part that is empty is `null`.

```bash
fluxserve launch --model google/diffusiongemma-26B-A4B-it --reasoning-parser gemma4 ...

curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "max_tokens": 1024,
  "chat_template_kwargs": {"enable_thinking": true}
}'
# the answer's message has two parts, for example:
# "message": {"role": "assistant", "content": "17 times 23 is 391.", "reasoning": "17 * 23 = 17 * 20 + 17 * 3 ..."}
```

- The `thought` label that opens the channel and the whitespace at the thinking's end are dropped.
- An answer cut by `max_tokens` inside the thinking is all `reasoning`, with `content` `null`.
- A request without `enable_thinking` normally has no channel: its whole output is the `content`.
- A streamed request carries each chunk's two parts in the same two fields.
- The parser only changes how the output is returned: `/v1/completions`, the generated tokens and the scheduling are
  the same with and without it.
