# Demo video script

About 2 minutes. Record the app with `python -m agneskernel.cli demo`, so nothing you click changes real data. Quit other
programs first. The words are about 220, which leaves room to breathe. Check any rules from the organisers on length first.

| Time | On screen | Say |
|---|---|---|
| 0:00 | Slide 2, the 41.97× | "This AI-style shortcut looked forty-two times faster than NumPy, and every answer was correct. It was cheating: it had saved its last answer. So how do you trust fast code that you didn't write?" |
| 0:15 | Home, the title | "This is AgnesKernel. Agnes AI models rewrite slow numerical code, and nothing is accepted until it has been checked." |
| 0:25 | Proof, See details, the race. Press play | "Here are seven approved kernels against the originals. The image filter is eighteen point seven times faster on sixty-four-bit numbers, on this Apple M5." |
| 0:38 | Switch the race to one core | "For most of them, the gain comes from using all ten cores. On one core, some are no faster, and we show that too." |
| 0:48 | The run with nine kernels, pick 1A | "Agnes wrote nine kernels here and we kept one. This one passed every check once, then failed on fresh inputs." |
| 1:00 | New run, choose Pairwise distance, start | "Let's do one live. Agnes writes three versions. We read each one before it runs, run it with no access to our files, and test it on inputs it has never seen." |
| 1:15 | The rounds filling in (speed this part up, and say so on screen) | "When one fails, the error goes back to Agnes, and it repairs its own code." |
| 1:28 | The result, then the approve box | "This one passed, so now a person decides. If I approve, the evidence is signed." |
| 1:38 | Same page, certificate. Change one character | "Change a single character and the certificate no longer matches. It is rejected." |
| 1:48 | Red team page | "We attack our own checks too. All fifty broken kernels we wrote are caught." |
| 1:56 | Last slide | "AI writes it faster. We check it is right. We are The Companions." |

**Before you record**

- A live run takes 40 to 105 seconds and may fail. Keep a failed take: it shows the checks working.
- If you cut or speed up the wait, put "sped up" on the screen.
- The first line says "AI-style" because *we* wrote that kernel as an attack. Agnes did not write it.
- Never show `.env`, a terminal with the key, or the fleet join command.
