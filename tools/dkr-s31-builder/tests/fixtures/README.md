# Host-only catalogue fixture

This archive is a small fixture for the Candle consumer CI, not a deployment
bundle. It preserves ABI declarations but deliberately uses empty PTX
implementations. Never run these images on a GPU.

The Python utility derives the fixture from a converted V2 PTX catalogue
without compiling the kernels. The consumer workflow checks out this tool
branch at an immutable commit and does not execute this generator.
