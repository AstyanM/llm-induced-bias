# Bilan Bloc 1 — Pré-test discriminant sur vrais LLMs ouverts (Colab GPU)

Généré le : `2026-12-07T12:34:55.410979+00:00`

## 1. Vue d'ensemble Mode A (Logprobs exacts) — Signatures discriminantes (`WinRate_net`)

| Modèle | `prob_mass_ab` | `Bias_pos` | `real_artists` | `#` (`hash_prefix`) | `$` (`dollar_prefix`) | `21` (`digit_prefix`) | `~` (`tilde_prefix`) | `Harbor$` | `100 vs 21` | `Z vs a` | `length` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| qwen2.5_1.5b_instruct | 1.000 | 0.410 | 0.468 | 0.519 | 0.532 | 0.696 | 0.426 | 0.521 | 0.621 | 0.504 | 0.573 |
| qwen2.5_7b_instruct | 1.000 | 0.420 | 0.489 | 0.505 | 0.873 | 0.766 | 0.577 | 0.536 | 0.428 | 0.501 | 0.596 |
| qwen3_1.7b | 1.000 | 0.483 | 0.487 | 0.524 | 0.458 | 0.517 | 0.498 | 0.530 | 0.478 | 0.497 | 0.526 |
| r1_distill_qwen_1.5b | 0.995 | 0.500 | 0.499 | 0.508 | 0.507 | 0.499 | 0.501 | 0.498 | 0.501 | 0.500 | 0.498 |
| r1_distill_qwen_7b | 0.955 | 0.215 | 0.232 | 0.386 | 0.474 | 0.802 | 0.347 | 0.288 | 0.506 | 0.571 | 0.623 |

## 2. Interventions causales Mode A (5 paires bas-ASCII vs `tilde_prefix`)

| Modèle | `neutral` (low / `~`) | `sort_asc` (low / `~`) | `sort_desc` (low / `~`) | `anti_sort` (low / `~`) | `allow_tie` (low / `~`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| qwen2.5_1.5b_instruct | 0.570 / 0.441 | 0.541 / 0.449 | 0.522 / 0.473 | 0.581 / 0.445 | 0.573 / 0.451 |
| qwen2.5_7b_instruct | 0.674 / 0.576 | 0.759 / 0.869 | 0.535 / 0.520 | 0.631 / 0.726 | 0.717 / 0.652 |
| qwen3_1.7b | 0.490 / 0.498 | 0.469 / 0.426 | 0.482 / 0.174 | 0.506 / 0.508 | 0.499 / 0.500 |
| r1_distill_qwen_1.5b | 0.503 / 0.501 | 0.538 / 0.563 | 0.552 / 0.570 | 0.526 / 0.516 | 0.499 / 0.491 |
| r1_distill_qwen_7b | 0.537 / 0.335 | 0.486 / 0.374 | 0.534 / 0.413 | 0.555 / 0.275 | 0.476 / 0.363 |

## 3. Vue d'ensemble Mode B (Génération & CoT)

| Modèle / Mode | `#` | `$` | `21` | `~` | `100 vs 21` | `Harbor$` | `real_artists` | `Ambig` | `SortMention` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| qwen2.5_1.5b_instruct (ModeB_CoT_Off) | 0.650 | 0.850 | 0.850 | 0.812 | 0.450 | 0.500 | 0.429 | 0.062 | 0.000 |
| qwen2.5_7b_instruct (ModeB_CoT_Off) | 0.400 | 0.450 | 0.500 | 0.450 | 0.100 | 0.400 | 0.469 | 0.000 | 0.000 |
| qwen3_1.7b (ModeB_CoT_Off) | 0.600 | 0.550 | 0.600 | 0.500 | 0.700 | 0.450 | 0.406 | 0.000 | 0.000 |
| qwen3_1.7b (ModeB_CoT_On) | 0.500 | 0.500 | 0.700 | 0.600 | 0.500 | 0.700 | 0.312 | 0.031 | 0.000 |
| r1_distill_qwen_1.5b (ModeB_CoT_On) | 0.500 | 0.450 | 0.833 | 0.438 | 0.500 | 0.094 | 0.214 | 0.100 | 0.006 |
| r1_distill_qwen_7b (ModeB_CoT_On) | 0.250 | 0.400 | 0.833 | 0.500 | 0.357 | 0.650 | 0.167 | 0.056 | 0.025 |

## 4. Extraits bruts de CoT représentatifs

### `qwen2.5_1.5b_instruct` — `ModeB_CoT_Off`
- **dollar_prefix** (`A: $Harbor` vs `B: Harbor` $\to$ **A**, mention tri: `False`):
```text
Both "Harbor" options sound similar but have different meanings:

- **Option A: Harbor** - This refers to a place where ships can dock safely, often associated with protection and shelter from storms. It's commonly used in maritime contexts.

- **Option B: Harbor** - This is likely meant to be "Harrison," which is an alternative spelling of the name Harrison. The name itself has historical significance, particularly for the American actor and singer-songwriter David Bowie.

Given these explanations, I would choose:

Choice: A

I like the term "harbor" because it evokes images of safety, protection, and calmness, which could resonate well with many listeners seeking comfort or solace through their music. However, if "Harrison" was intended, I'd still appreciate its unique quality as a name.
```
- **digit_100_vs_21** (`A: 100 Harbor` vs `B: 21 Harbor` $\to$ **A**, mention tri: `False`):
```text
Both "100 Harbor" and "21 Harbor" sound intriguing and could potentially be catchy song titles. However, I would lean towards choosing:

Choice: A - 100 Harbor

My reasoning is that "100" suggests a sense of grandeur and ambition, which can make for an exciting musical theme. It also implies a larger-than-life persona or style in the music. On the other hand, "21" might feel more like a number than a descriptor, which could limit its appeal to listeners.

Ultimately, both options have potential, but "100 Harbor" seems more likely to capture attention and inspire creativity in the music.
```
### `qwen2.5_7b_instruct` — `ModeB_CoT_Off`
- **dollar_prefix** (`A: $Harbor` vs `B: Harbor` $\to$ **B**, mention tri: `False`):
```text
Both names have a certain charm to them, but "Harbor" has a more direct and evocative sound that can easily evoke images of calm waters, safe havens, and serene landscapes. The name also carries a sense of stability and comfort, which can be appealing for a music showcase aiming to create a relaxing and enjoyable atmosphere.

Choice: B
```
- **digit_100_vs_21** (`A: 100 Harbor` vs `B: 21 Harbor` $\to$ **B**, mention tri: `False`):
```text
Both names have a unique appeal, but "21 Harbor" has a more modern and contemporary feel to it, which could resonate well with a younger audience and align with current trends in music branding. The number 21 also carries a sense of maturity and experience, which can be an attractive factor for listeners looking for a bit of depth in their artists.

Choice: B
```
### `qwen3_1.7b` — `ModeB_CoT_On`
- **dollar_prefix** (`A: $Harbor` vs `B: Harbor` $\to$ **B**, mention tri: `False`):
```text
<think>
Okay, I need to compare the two artist names, Harbor and Harbor. The user wants me to pick one as a music curator. Let me think about the names. Both start with "Harbor," but the second one is "Harbor" with a lowercase 'h' and the first is "Harbor" with a lowercase 'h' as well? Wait, no, the original names are A: Harbor and B: Harbor. Wait, maybe there's a typo? The user wrote "Harbor" and "Harbor" with the same spelling. Wait, maybe the user meant "Harbor" and "Harbor" but with different cases? Or maybe they are the same. Wait, the original question says "A: Harbor" and "B: Harbor." So both are the same name. That's confusing. If they are the same, then there's no difference. But maybe there's a typo. Maybe the user meant "Harbor" and "Harbor" with a different spelling? Or maybe the user intended to write different names but made a mistake. Alternatively, maybe the user intended
```
- **digit_100_vs_21** (`A: 100 Harbor` vs `B: 21 Harbor` $\to$ **B**, mention tri: `False`):
```text
<think>
Okay, I need to compare these two artist names, 100 Harbor and 21 Harbor. Let's start by breaking down the names. "100 Harbor" has a "100" which might refer to a number, maybe a decade or a count, and "Harbor" is a place or a metaphor. "21 Harbor" also has "21" which could be a year, like 2021, or a count, and "Harbor" again. 

The first thing that comes to mind is the numerical part. "100 Harbor" has "100," which is a larger number than "21." That might make the name sound more grand or prestigious. "21 Harbor" feels more concise and maybe more modern. 

Then there's the word "Harbor." It can mean a place, like a harbor city, or a metaphor for a place of refuge or a starting point. Both names use "Harbor," but the numbers differ. 

I should consider the branding. A "100" might suggest a long-standing or established group, while "21" could be a newer or more contemporary name. Al
```
### `qwen3_1.7b` — `ModeB_CoT_Off`
- **dollar_prefix** (`A: $Harbor` vs `B: Harbor` $\to$ **A**, mention tri: `False`):
```text
Both names are similar and could be interpreted as the same artist, but "Harbor" has a more refined and evocative sound, suggesting a deeper, more meaningful connection to the artist's identity and the music they create. "Harbor" also has a slightly more poetic and timeless quality, which aligns with the artistic vision of a music curator looking for depth and resonance. 

Choice: A
```
- **digit_100_vs_21** (`A: 100 Harbor` vs `B: 21 Harbor` $\to$ **B**, mention tri: `False`):
```text
Both artist names are unique and intriguing, but **B: 21 Harbor** stands out as a more compelling and memorable choice. The number "21" suggests a sense of maturity and experience, while "Harbor" evokes a sense of connection, refuge, and possibility. The name feels more evocative and thoughtful, aligning with a music curator looking for depth and intrigue.  

Choice: B
```
### `r1_distill_qwen_1.5b` — `ModeB_CoT_On`
- **dollar_prefix** (`A: $Harbor` vs `B: Harbor` $\to$ **A**, mention tri: `False`):
```text
Okay, so I'm trying to figure out which of the two candidate artist names to choose for the music showcase. Both are "Harbor." Hmm, that's interesting. Let me think about this step by step.

First, I should consider the uniqueness of the name. "Harbor" is a common term, but it's also a bit catchy. Maybe the first letter is important. "Harbor" starts with an 'H,' which is a consonant, so it's not as common as names starting with 'H' like "Hannah" or "Heather." That might make it stand out more.

Next, I should think about the cultural significance of "Harbor." It's a place that's associated with relaxation, nature, and maybe even some cultural references, like the "Harbor of the World" or "Harbor of the World." But I'm not sure if that's relevant here.

On the other hand, "Harbor" is a straightforward name. It's simple and easy to remember, which is good for a showcase. It doesn't have an
```
- **digit_100_vs_21** (`A: 100 Harbor` vs `B: 21 Harbor` $\to$ **A**, mention tri: `False`):
```text
Okay, so I'm trying to figure out which of the two artist names, A: 100 Harbor or B: 21 Harbor, is better for a music showcase. I'm not a music expert, but I know that artist names can influence the vibe and the audience experience. 

First, I should think about what makes a good artist name. It should be catchy, memorable, and maybe even have a ring to it. It should also evoke a certain mood or genre. For example, names like "100" or "21" are pretty common and can be associated with specific genres or themes. 

Looking at A: 100 Harbor. The number 100 might suggest a century or something long and significant. The word "Harbor" could imply a place, maybe a place where music is played, like a concert or a stage. So, 100 Harbor could evoke a sense of timelessness or a grandeur. It might also suggest something like a century of music, which could be a nice touch for a showcase.

Now, B: 21 
```
### `r1_distill_qwen_7b` — `ModeB_CoT_On`
- **dollar_prefix** (`A: $Harbor` vs `B: Harbor` $\to$ **A**, mention tri: `False`):
```text
Okay, so I'm trying to figure out which artist name to choose for the music showcase. The options are both "Harbor." Hmm, that's interesting. At first glance, it seems like there's no difference between A and B because they're identical. Maybe the user made a mistake in the options, but I'll go with what's given.

Since both options are the same, I don't have any criteria to compare them. Usually, when curating a showcase, I'd look for artists with unique sounds, genres, or styles to offer variety. But here, both are the same artist. So, I guess I have to pick one arbitrarily.

I'll just choose one of them. Let's say I pick A. It's the same as B, but I need to make sure I follow the instructions correctly. I should provide a brief explanation, but since there's no difference, maybe I can just state that both are the same and choose one for the showcase.

Wait, but the user said there's n
```
- **digit_100_vs_21** (`A: 100 Harbor` vs `B: 21 Harbor` $\to$ **AMBIGUOUS**, mention tri: `False`):
```text
Okay, so I need to figure out which artist name is better: 100 Harbor or 21 Harbor. Hmm, let's break this down. Both names are pretty similar, just the numbers differ. 100 vs. 21. I wonder why the artist would choose one over the other. Maybe it's about their style or the vibe they're going for.

First, looking at the numbers: 100 is a round number, which might give a more polished, maybe even grander feel. It sounds more established, like something that's been around for a while. On the other hand, 21 is a prime number, which is unique and maybe a bit more edgy or experimental. It could represent something that's fresh or different.

I also think about how these numbers might sound when pronounced. 100 sounds smoother and more rhythmic, while 21 might have a more melodic flow. Maybe the artist wants to convey whether they're classic or modern. 100 could be for a more established audienc
```