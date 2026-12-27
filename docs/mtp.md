# MTP and speculative decoding

Avalon serves both models with a small MTP draft head. The draft head is loaded with `-md` / `--spec-draft-model`; the
speculative types are selected with `--spec-type`:

- Qwen3.8-Flash-Next: `--spec-type ngram-simple,draft-mtp` with `-ubd 256`.
- Qwen4-35B-A3B: `--spec-type draft-mtp --spec-draft-n-max 4 -ubd 1024`.

The draft and target KV caches use `-ctkd q8_0 -ctvd q8_0` in the launcher commands.

## Adaptive draft length

The MTP draft's length is chosen token by token, up to `--spec-draft-n-max` (4 by default): a draft token is kept while
its chance of acceptance pays for its verification. The chance comes from the draft's confidence and the request's
acceptance so far; the cost comes from the step's clock and the experts it runs on the CPU. Against 2 fixed drafts, on
replays of ten kinds of text (Spec-Bench's six, essays in English and French, a code rewrite, a code edit):

- +5.2% on average, worst -0.2%;
- +4 to 6% on the server's short answers.

`LLAMA_MTP_ADAPT=0` drafts `--spec-draft-n-max` tokens every step, as before (2 was the advice). Diagnostic variables
`LLAMA_MTP_STATS` and `LLAMA_MTP_ADAPT_LOG` are listed in [options.md](options.md#mtp-and-speculation).

For Qwen4-35B-A3B, the installer uses `--spec-draft-n-max 4` since Dec 14 (#162), faster than a fixed 2 tokens on code
and reasoning with the draft vocabulary and HRX.

DFlash drafts have their own adaptive/confidence knobs (`LLAMA_DFLASH_ADAPT`, `LLAMA_DFLASH_CONF`,
`LLAMA_DFLASH_RULE`, `LLAMA_DFLASH_CITRON_CUTOFF`, `LLAMA_DFLASH_PACK`); see
[options.md](options.md#mtp-and-speculation).

## Draft vocabulary

The draft proposes only the tokens of a list, its LM head cut to them at load (`--spec-draft-vocab`, FR-Spec), so a
smaller list makes each draft step faster and a token outside the list is never drafted. The installer asks which
languages the answers will be in:

| value | list |
|---|---|
| `auto` (default) | the computer's languages at each start |
| `en-fr` | English, code, French (70k tokens) |
| `cjk` | English, code, Chinese, Japanese, Korean (106k) |
| `latin` | English, code, German, Spanish, French, Polish... (62k) |
| `fr` | English, code, French (46k, Strata's smaller English base) |
| `cyrillic` | English, code, Russian, Ukrainian... (59k) |
| `arabic` | English, code, Arabic (49k) |
| `en` | English and code (41k) |
| `full` | every token (no list: a slower draft) |

`AVALON_DRAFT_VOCAB=<list>` overrides the choice at install and at each start (the launcher reads it again; `auto` is
resolved from the locale at each start). The lists are in [data/draft-vocab](../data/draft-vocab/README.md); `en-fr` is
drluoto's FR-Spec list with Strata's French tokens, the others are Strata's.

`auto` follows Strata's rule (any Chinese, Japanese or Korean locale takes `cjk`; else the first other script's list; else
`en-fr`), except that English, French and no locale take `en-fr`. Qwen3.8-Flash-Next with `en-fr`, against its former MTP
head (drluoto's list alone): English equal, French +11%.
