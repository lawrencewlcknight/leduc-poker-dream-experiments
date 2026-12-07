# Third-party provenance for the DREAM reference port

The new `dream_poker/steinberger_dream*.py` modules port algorithm, network,
observation and replay behavior from Eric Steinberger's DREAM repository,
including its bundled PokerRL, pinned at
`d2c5e31da09b26103051c58f5040399987668bbd`:
https://github.com/EricSteinberger/DREAM/tree/d2c5e31da09b26103051c58f5040399987668bbd

The paper is Steinberger, Lerer and Brown (2020), *DREAM: Deep Regret
minimization with Advantage baselines and Model-free learning*:
https://arxiv.org/abs/2006.10410

Source files and hashes are recorded in
`experiments/leduc_poker/dream_steinberger_reference/author_source_manifest.json`.

The port reuses the Leduc game mapping, own-reach archive evaluation,
complete-iteration checkpoint design, experiment runner and cloud conventions
from this project's author-reference SD-CFR work in
`leduc-poker-deep-cfr-experiments` (Experiment 32). That work adapted the
MIT-licensed Eric Steinberger Deep-CFR repository at `2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5`
and PokerRL at `e02ea667061b96912e424231da071b6f20a262f7`. DREAM's newer
observation schema, networks and optimizer semantics are separately validated;
they are not the old SD-CFR feature layout or historical Adam implementation.

The author implementation has been adapted to OpenSpiel and modern scalar
PyTorch operations, with compact replay storing immutable input-table IDs.
All policy inputs remain information-set restricted; only the training critic
receives both private hands. Source reservoir replacement and the initial
independent sampling critic are preserved. Full resume additionally saves the
circular-buffer write position and last accepted importance normalizers omitted
from the released serialization. The first archived model consistently follows
the author's exact-best-response API; its inconsistent single-observation
uniform shortcut is not used. Terminal next-Q computations, masked to zero in
the source, are skipped. Experiment README and runtime fidelity metadata record
these decisions and local timing/evaluation choices.

## License

The following MIT notice covers DREAM and its bundled PokerRL contributions
(Copyright 2019 and 2020 Eric Steinberger):

Copyright (c) 2020 Eric Steinberger

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
