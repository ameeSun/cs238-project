# Draft request for additional independent modern-DQN runs

Status: draft only. No message or issue has been sent or posted.

Subject: Two additional independent Breakout modern-DQN training runs

Hello,

Thank you for releasing the atari-agents checkpoints. We are using your modern-DQN Breakout runs 0, 1, and 2 in a frozen-policy study of sharing control between pretrained agents, with no new RL training.

Do you have two additional independently trained Breakout modern-DQN runs available beyond the three currently published? We need separate training runs with the same architecture and modern training settings, rather than extra checkpoints from runs 0–2. We currently use each run's `model_50000000.gz` checkpoint.

If such runs exist, could you share the corresponding final checkpoint files and enough metadata to establish their independent run identities and compatibility—for example, seeds/run IDs, training-frame counts, optimizer/loss settings, and confirmation of the same observation processing and sticky-action/life-loss protocol? File checksums and applicable model-usage terms would also be helpful. We do not need replay buffers or private training source code.

We will retain the supplied `gogianu2022agents` citation. If only the three released modern-DQN runs are available, confirmation would help us finalize the study's scope.

Thank you.
