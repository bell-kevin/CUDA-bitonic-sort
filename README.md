<a name="readme-top"></a>

# CUDA Bitonic Sort

Sorts 1,073,741,824 numbers on an NVIDIA graphics card in 1.75 seconds, twice as fast as the published code it started from.

![Bar chart of the time to sort 1,073,741,824 values: baseline 3,501 ms, no idle threads 3,498 ms, merged passes 1,978 ms, four pairs per thread 1,750 ms](docs/images/sort-times.svg)

A bitonic sort compares and swaps numbers in a fixed pattern that never depends on the data. Every comparison in a step can run at the same time, which is what a graphics card is good at. This project takes a simple CUDA version and makes it faster in three steps. Each step is a program of its own that you can run and compare.

## Results

| Version | Time | Speedup | Launches |
| --- | ---: | ---: | ---: |
| [Baseline](src/baseline.cu) | 3,501 ms | 1.00x | 465 |
| [No idle threads](src/no_idle_threads.cu) | 3,498 ms | 1.00x | 465 |
| [Merged passes](src/merged_passes.cu) | 1,978 ms | 1.77x | 261 |
| [Four pairs per thread](src/four_pairs.cu) | 1,750 ms | 2.00x | 220 |

A launch is one trip through the whole 4 GB array, and in every version a trip takes about 7.5 to 8 ms. That explains the results:

- **What didn't help:** giving the idle threads work changed nothing, most likely because they never touched memory in the first place.
- **What did help:** doing more steps per launch. Merging cuts the launches by 1.78x, and the sort runs 1.77x faster.

There is also a short [report](docs/report.pdf) with the same measurements.

## How it works

![Eight numbers pass through three rounds of compare and swap steps and come out in order](docs/images/sorting-network.svg)

At full size there are 30 rounds and 465 steps, and each step makes 536,870,912 comparisons.

1. **Baseline:** one thread per number, and one launch per step. Half of the threads find that their partner is already doing the work, so they stop.
2. **No idle threads:** new indexing gives every thread its own pair, so half as many threads do the same work.
3. **Merged passes:** once a step only compares numbers up to 256 places apart, everything a block of 256 threads needs stays inside that block. Up to nine steps then run in one launch, with a barrier between them.
4. **Four pairs per thread:** each block covers 2,048 numbers instead of 512, so up to eleven steps fit in one launch.

## Build and run

You need an NVIDIA card with 4 GB of free memory, another 4 GB of free RAM, and the CUDA Toolkit. The results above used CUDA 12.

```bash
git clone https://github.com/bell-kevin/CUDA-bitonic-sort.git
cd CUDA-bitonic-sort
nvcc -arch=sm_86 src/four_pairs.cu -o four_pairs
./four_pairs
```

Change `sm_86` to match your card. The program fills an array with random numbers, sorts it and checks the result:

```
Kernel wall time elapsed: 1749.7 ms
Array sorted correctly
All values present exactly once
```

The other three versions build the same way. To sort fewer numbers, lower `ARRAY_SIZE` near the top of the file, or `BLOCKS` in the baseline.

## Limits

- The array length has to be a power of two, and it is set when you compile.
- The times cover the sort itself, not copying the data to the card and back.
- Each time comes from a single run, compiled for compute capability 8.6. The card's model wasn't written down.
- `four_pairs.cu` sorts 32-bit integers, and the other three sort floats. Both take four bytes per number.

## Credits

The baseline is [a CUDA bitonic sort published by mre](https://gist.github.com/mre/1392067), based on an older Tools of Computing example. The timing, the result checks and the three faster versions were added here.

The project began in Brad Peterson's graduate parallel programming course at Weber State University, which set the three ideas to try.

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE). The code it started from is marked BSD 3 by its author.

--------------------------------------------------------------------------------------------------------------------------
== We're Using GitHub Under Protest ==

This project is currently hosted on GitHub.  This is not ideal; GitHub is a
proprietary, trade-secret system that is not Free and Open Source Software
(FOSS).  We are deeply concerned about using a proprietary system like GitHub
to develop our FOSS project. I have a [website](https://bell-kevin.github.io/) where the
project contributors are actively discussing how we can move away from GitHub
in the long term.  We urge you to read about the [Give up GitHub](https://GiveUpGitHub.org) campaign 
from [the Software Freedom Conservancy](https://sfconservancy.org) to understand some of the reasons why GitHub is not 
a good place to host FOSS projects.

If you are a contributor who personally has already quit using GitHub, please
email me at **bellKevin@pm.me** for how to send us contributions without
using GitHub directly.

Any use of this project's code by GitHub Copilot, past or present, is done
without our permission.  We do not consent to GitHub's use of this project's
code in Copilot.

![Logo of the GiveUpGitHub campaign](https://sfconservancy.org/img/GiveUpGitHub.png)

<p align="right"><a href="#readme-top">back to top</a></p>
