# With Lemonade (untested)

[Lemonade](https://github.com/lemonade-sdk/lemonade) can run Avalon's `llama-server` in place of its own ROCm build:

- start `lemond` with `LEMONADE_LLAMACPP_ROCM_BIN=/path/to/Avalon/build/bin/llama-server` (for the systemd service, in
  its environment);
- list the model where it is with `lemonade config set extra_models_dir=/path/to/models` (the 33 parts are one model;
  `lemonade list` gives its name);
- give it Avalon's settings in `recipe_options.json`: `"ctx_size": 262144`, `"llamacpp_backend": "rocm"` and
  `"llamacpp_args": "-b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 -md
  /path/to/models/Qwen3.8-Flash-Next-Avalon-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf --spec-type
  ngram-simple,draft-mtp -ubd 256 -ctkd q8_0 -ctvd q8_0"`.

Lemonade adds the model, the context, the port, `--jinja` and `--parallel 1` itself and no `-ngl`, so `--fit` keeps
placing the model. Not tried yet: if you do, please open an issue with what worked or not.
