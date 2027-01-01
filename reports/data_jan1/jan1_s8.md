## 8. Anything surprising (numbers from the sections above; Qwen | Llama)

1. **T1 does not chain "find in English, then translate".** Among F2-right items whose answer the parent can translate, T1's F1 is 13 | 20% for proper nouns and 13 | 24% for common nouns, vs 97 | 96% for years (§4.4). Predicted → actual F1: RU 80→16 | 73→23.
2. **T7 reaches the two-step prediction:** DE 78→77 | 83→84, RU 72→70 | 68→74, UR 14→13 | 42→39. On Llama the prediction also equals the teacher's F1 (DE 86 vs 86, HI 69 vs 71, AS 32 vs 30). In-model transfer looks capped at "found × the parent can translate". For Qwen HI the binding limit is translation: 62 of 163 found items are translatable (§4).
3. **T10-all beats the cap only in its training languages** (F1 92–100). Held-out UR stays at it: 17→21 | 38→38, F3 28 | 75 (§2, §4).
4. **The Qwen teacher is not a ceiling:** teacher F1 HI 24, AS 28, UR 16, and T10-all's teacher-normalised F3 reaches AS 191, HI 167. Qwen T7 ZH F1 88 beats its teacher (65), though ZH is not a distillation language (§2).
5. **T1 fails by writing the English label** (RU 77 | 77%, HI 54 | 56% of failures). T7's failures are "other wrong" (RU 74 | 79), largely phonetic transliterations the exact ICU match misses (§3).
6. **M1 puts the failure at the output:** the EN form is top-1 from block 6–14, and the target form is top-1 at some block for 76–100% of T1 items. At the last block the EN form wins: HI 44 vs 83 | 58 vs 90, RU 65 vs 88 | 77 vs 93 (§5.2).
7. **D4 cannot show "meaning reached".** Native facts never cluster by fact (peak −0.22 | −0.21); trained arms go positive only at blocks 22–23 (the answer token). Concept alignment is at chance. Why-chain link 3 in the report needs rewording (§5.3).
8. **Self-distillation removes the pull toward English:** T1's LPI turns negative from step 20 | 60 (final −7.1 | −3.7); T7's stays positive (+2.8 | +4.0). Qwen's as-run H18 peak falls before EN is learned; the post-hoc value is 13.6 [4.5, 25.7] (§5.6).
9. **Language neurons differ by model.** Llama T1 EN-neurons off: DE/TR/ZH −15 to −16, EN 0. Qwen: −1.7 overall (§5.4).
10. **Causal patches barely rescue.** Only three net rescues have CI > 0: Qwen teacher steering 12, Llama T3 translation vector 25, Llama T7 entity read 10. Several tests break > 5% of correct items (§5.1).
11. **Qwen geometry is saturated** (median CKA distance 0.92 vs 0.21), so its nearest-language pairs are implausible (DE→UK, HI→HU). Use Llama for per-language geometry claims (§7).
12. **Llama MEMIT collapsed the model** (generation 0 everywhere). AlphaEdit transfers like fine-tuning: EN 98, HI 35, UR 29 (§6).
