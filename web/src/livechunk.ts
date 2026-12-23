/**
 * Live speech is translated in chunks while a phrase is still being spoken. A chunk must not end
 * inside a sign that takes several spoken words: "thank" + "you" sent separately becomes
 * THANK-YOU followed by a stray YOU.
 */

const norm = (word: string) => word.toLowerCase().replace(/[^a-z0-9']/g, "");

/** Spoken words of every sign whose gloss joins several words, e.g. THANK-YOU -> ["thank", "you"]. */
export function multiWordSigns(glosses: Iterable<string>): string[][] {
  const out: string[][] = [];
  for (const g of glosses) {
    const parts = g.toLowerCase().split("-").filter(Boolean);
    if (parts.length > 1) out.push(parts);
  }
  return out;
}

/**
 * How many leading words of an unfinished phrase are safe to translate now: all but the last
 * (the recognizer may still change it), minus any trailing words that start a multi-word sign.
 */
export function settledCount(words: string[], multiWord: string[][]): number {
  let stable = Math.max(0, words.length - 1);
  for (let again = true; again && stable > 0; ) {
    again = false;
    for (const sign of multiWord) {
      for (let k = Math.min(sign.length - 1, stable); k >= 1; k--) {
        if (sign.slice(0, k).every((part, i) => norm(words[stable - k + i]) === part)) {
          stable -= k;
          again = true;
          break;
        }
      }
      if (again) break;
    }
  }
  return stable;
}
