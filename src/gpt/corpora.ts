import type { PresetId } from "./types";

export interface BuiltInCorpus {
  id: Exclude<PresetId, "custom">;
  label: string;
  tagline: string;
  samplePrompts: string[];
  text: string;
}

const SHAKESPEARE_TEXT = `HAMLET:
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles,
And by opposing end them. To die: to sleep;
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to, 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep: perchance to dream: ay, there's the rub;
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil,
Must give us pause. There's the respect
That makes calamity of so long life;
For who would bear the whips and scorns of time,
The oppressor's wrong, the proud man's contumely,
The pangs of despised love, the law's delay,
The insolence of office and the spurns
That patient merit of the unworthy takes,
When he himself might his quietus make
With a bare bodkin?

POLONIUS:
Neither a borrower nor a lender be;
For loan oft loses both itself and friend,
And borrowing dulls the edge of husbandry.
This above all: to thine own self be true,
And it must follow, as the night the day,
Thou canst not then be false to any man.
Farewell: my blessing season this in thee!

LAERTES:
My necessaries are embark'd: farewell.
And, sister, as the winds give benefit
And convoy is assistant, do not sleep,
But let me hear from you.

OPHELIA:
Do you doubt that?

HORATIO:
Now cracks a noble heart. Good night, sweet prince;
And flights of angels sing thee to thy rest!

ROMEO:
But soft! What light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief,
That thou, her maid, art far more fair than she.
It is my lady, O, it is my love!
O, that she knew she were!
She speaks yet she says nothing: what of that?
Her eye discourses; I will answer it.
I am too bold, 'tis not to me she speaks.

JULIET:
O Romeo, Romeo! wherefore art thou Romeo?
Deny thy father and refuse thy name;
Or, if thou wilt not, be but sworn my love,
And I'll no longer be a Capulet.
'Tis but thy name that is my enemy;
Thou art thyself, though not a Montague.
What's in a name? That which we call a rose
By any other name would smell as sweet;
So Romeo would, were he not Romeo call'd,
Retain that dear perfection which he owes
Without that title.

ROMEO:
I take thee at thy word:
Call me but love, and I'll be new baptized;
Henceforth I never will be Romeo.

JULIET:
Good night, good night! parting is such sweet sorrow,
That I shall say good night till it be morrow.

MACBETH:
Is this a dagger which I see before me,
The handle toward my hand? Come, let me clutch thee.
I have thee not, and yet I see thee still.
Art thou not, fatal vision, sensible
To feeling as to sight? or art thou but
A dagger of the mind, a false creation,
Proceeding from the heat-oppressed brain?
To-morrow, and to-morrow, and to-morrow,
Creeps in this petty pace from day to day
To the last syllable of recorded time,
And all our yesterdays have lighted fools
The way to dusty death. Out, out, brief candle!
Life's but a walking shadow, a poor player
That struts and frets his hour upon the stage
And then is heard no more: it is a tale
Told by an idiot, full of sound and fury,
Signifying nothing.

LADY MACBETH:
What's done cannot be undone.
Come, you spirits that tend on mortal thoughts,
Fill me from the crown to the toe top-full
Of direst cruelty! Come, thick night,
And pall thee in the dunnest smoke of hell.

PROSPERO:
Our revels now are ended. These our actors,
As I foretold you, were all spirits and
Are melted into air, into thin air:
And, like the baseless fabric of this vision,
The cloud-capp'd towers, the gorgeous palaces,
The solemn temples, the great globe itself,
Yea, all which it inherit, shall dissolve,
And, like this insubstantial pageant faded,
Leave not a rack behind. We are such stuff
As dreams are made on, and our little life
Is rounded with a sleep.

ARIEL:
All hail, great master! grave sir, hail! I come
To answer thy best pleasure; be't to fly,
To swim, to dive into the fire, to ride
On the curl'd clouds, to thy strong bidding task
Ariel and all his quality.

JAQUES:
All the world's a stage,
And all the men and women merely players;
They have their exits and their entrances,
And one man in his time plays many parts,
His acts being seven ages. At first, the infant,
Mewling and puking in the nurse's arms.
And then the whining school-boy, with his satchel
And shining morning face, creeping like snail
Unwillingly to school.

ANTONY:
Friends, Romans, countrymen, lend me your ears;
I come to bury Caesar, not to praise him.
The evil that men do lives after them;
The good is oft interred with their bones;
So let it be with Caesar. The noble Brutus
Hath told you Caesar was ambitious:
If it were so, it was a grievous fault,
And grievously hath Caesar answer'd it.
Here, under leave of Brutus and the rest,
For Brutus is an honourable man;
So are they all, all honourable men,
Come I to speak in Caesar's funeral.

CASSIUS:
The fault, dear Brutus, is not in our stars,
But in ourselves, that we are underlings.
Men at some time are masters of their fates:
The fault lies in our hands and in our hearts.

BRUTUS:
There is a tide in the affairs of men,
Which, taken at the flood, leads on to fortune;
Omitted, all the voyage of their life
Is bound in shallows and in miseries.
On such a full sea are we now afloat;
And we must take the current when it serves,
Or lose our ventures.

PORTIA:
The quality of mercy is not strain'd,
It droppeth as the gentle rain from heaven
Upon the place beneath: it is twice blest;
It blesseth him that gives and him that takes:
'Tis mightiest in the mightiest: it becomes
The throned monarch better than his crown.

SONNET XVIII:
Shall I compare thee to a summer's day?
Thou art more lovely and more temperate:
Rough winds do shake the darling buds of May,
And summer's lease hath all too short a date:
Sometime too hot the eye of heaven shines,
And often is his gold complexion dimm'd;
And every fair from fair sometime declines,
By chance or nature's changing course untrimm'd;
But thy eternal summer shall not fade,
Nor lose possession of that fair thou owest;
Nor shall Death brag thou wander'st in his shade,
When in eternal lines to time thou growest:
So long as men can breathe or eyes can see,
So long lives this, and this gives life to thee.

SONNET CXVI:
Let me not to the marriage of true minds
Admit impediments. Love is not love
Which alters when it alteration finds,
Or bends with the remover to remove:
O no! it is an ever-fixed mark
That looks on tempests and is never shaken;
It is the star to every wandering bark,
Whose worth's unknown, although his height be taken.
Love's not Time's fool, though rosy lips and cheeks
Within his bending sickle's compass come:
Love alters not with his brief hours and weeks,
But bears it out even to the edge of doom.

SONNET XXIX:
When, in disgrace with fortune and men's eyes,
I all alone beweep my outcast state,
And trouble deaf heaven with my bootless cries,
And look upon myself and curse my fate,
Wishing me like to one more rich in hope,
Featured like him, like him with friends possess'd,
Desiring this man's art and that man's scope,
With what I most enjoy contented least;
Yet in these thoughts myself almost despising,
Haply I think on thee, and then my state,
Like to the lark at break of day arising
From sullen earth, sings hymns at heaven's gate;
For thy sweet love remember'd such wealth brings
That then I scorn to change my state with kings.

KING LEAR:
How sharper than a serpent's tooth it is
To have a thankless child! Blow, winds, and crack your cheeks!
Rage, blow! You cataracts and hurricanoes, spout
Till you have drench'd our steeples, drown'd the cocks!
Nothing will come of nothing: speak again.

CORDELIA:
Unhappy that I am, I cannot heave
My heart into my mouth: I love your majesty
According to my bond; nor more nor less.

KING HENRY:
Once more unto the breach, dear friends, once more;
Or close the wall up with our English dead!
In peace there's nothing so becomes a man
As modest stillness and humility:
But when the blast of war blows in our ears,
Then imitate the action of the tiger;
Stiffen the sinews, summon up the blood.
We few, we happy few, we band of brothers;
For he to-day that sheds his blood with me
Shall be my brother; be he ne'er so vile,
This day shall gentle his condition.

DUKE ORSINO:
If music be the food of love, play on;
Give me excess of it, that, surfeiting,
The appetite may sicken, and so die.
That strain again! it had a dying fall:
O, it came o'er my ear like the sweet sound,
That breathes upon a bank of violets,
Stealing and giving odour!

MALVOLIO:
Some are born great, some achieve greatness,
And some have greatness thrust upon 'em.
Be not afraid of greatness: remember this hour.

PUCK:
Lord, what fools these mortals be!
If we shadows have offended,
Think but this, and all is mended,
That you have but slumber'd here
While these visions did appear.

RICHARD:
Now is the winter of our discontent
Made glorious summer by this sun of York;
And all the clouds that lour'd upon our house
In the deep bosom of the ocean buried.
A horse! a horse! my kingdom for a horse!

HAMLET:
What a piece of work is a man! how noble in reason!
how infinite in faculty! in form and moving how express
and admirable! in action how like an angel!
in apprehension how like a god! the beauty of the world!
the paragon of animals! And yet, to me, what is this
quintessence of dust? Man delights not me: no, nor woman neither.
Good night, sweet prince. There are more things in heaven and earth,
Horatio, than are dreamt of in your philosophy.
Speak the speech, I pray you, as I pronounced it to you,
trippingly on the tongue.

OTHELLO:
Who steals my purse steals trash; 'tis something, nothing;
'Twas mine, 'tis his, and has been slave to thousands;
But he that filches from me my good name
Robs me of that which not enriches him
And makes me poor indeed.

IAGO:
O, beware, my lord, of jealousy;
It is the green-eyed monster which doth mock
The meat it feeds on. Good name in man and woman,
Is the immediate jewel of their souls.

BANQUO:
The instruments of darkness tell us truths,
Win us with honest trifles, to betray's
In deepest consequence.

MACDUFF:
Let us rather hold fast the mortal sword,
And like good men bestride our down-fall'n birthdom.
The night is long that never finds the day.

CLEOPATRA:
Give me my robe, put on my crown; I have
Immortal longings in me. Now no more
The juice of Egypt's grape shall moist this lip.

ENOBARBUS:
Age cannot wither her, nor custom stale
Her infinite variety.

BENEDICK:
Man is a giddy thing, and this is my conclusion.
I will live a bachelor, yet love may turn my mind.

BEATRICE:
I would rather hear my dog bark at a crow than a man swear he loves me.
A star danced, and under that was I born.

VIOLA:
O time, thou must untangle this, not I;
It is too hard a knot for me to untie!
Care's an enemy to life, yet hope endures.

MIRANDA:
O, wonder! How many goodly creatures are there here!
How beauteous mankind is! O brave new world,
That has such people in't!

PROSPERO:
'Tis new to thee. The rarer action is
In virtue than in vengeance. Now my charms are all o'erthrown,
And what strength I have's mine own,
Which is most faint. Let your indulgence set me free.

HAMLET:
There is nothing either good or bad, but thinking makes it so.
The readiness is all. If it be now, 'tis not to come;
if it be not to come, it will be now;
if it be not now, yet it will come: the readiness is all.
The rest is silence.

HORATIO:
Good night, sweet prince,
And flights of angels sing thee to thy rest.

SONNET LXXIII:
That time of year thou mayst in me behold
When yellow leaves, or none, or few, do hang
Upon those boughs which shake against the cold,
Bare ruin'd choirs, where late the sweet birds sang.
In me thou see'st the twilight of such day
As after sunset fadeth in the west,
Which by and by black night doth take away,
Death's second self, that seals up all in rest.

SONNET XXX:
When to the sessions of sweet silent thought
I summon up remembrance of things past,
I sigh the lack of many a thing I sought,
And with old woes new wail my dear time's waste:
Then can I drown an eye, unused to flow,
For precious friends hid in death's dateless night,
And weep afresh love's long since cancell'd woe,
And moan the expense of many a vanish'd sight.
`;

const PROVERBS_TEXT = `A quiet mind sees further than a loud tongue.
Small habits build the house that ambition promises.
Patience turns steep hills into steady paths.
Measure twice before you shape the timber.
The map is helpful, yet the road teaches truth.
Kindness costs little and travels far.
Where attention goes, clarity quietly follows.
Begin with one honest step rather than ten grand plans.
Still water reflects the sky without effort.
Wisdom listens first and speaks last.
Strength grows where excuses stop.
A clear question is already half the answer.
Craftsmanship lives in the details nobody rushes.
Fear grows in shadows and shrinks in daylight.
Every master began as a curious student.
Truth requires fewer words than clever excuses.
Leave every room calmer than you found it.
Consistency outlasts sudden bursts of energy.
Simple tools outlive complicated gadgets.
Read deeply so your thoughts have firm roots.
A good listener hears what silence tries to say.
Time reveals the grain inside every promise.
Guard your focus as carefully as your coins.
Learn from mistakes quickly and leave pride behind.
Better a small candle than cursing the night.
Gentle words bend iron faster than anger.
The tree that bends with the wind survives the storm.
Knowledge stacks up; wisdom trims away excess.
Keep your compass steady when the weather shifts.
Curiosity opens doors that certainty locks shut.
Rest is part of the craft, not the opposite of work.
Short sentences carry heavy truths best.
Do the hard work early while the mind is bright.
Gratitude turns ordinary days into quiet wealth.
Trust is built by inches and spent by miles.
An open notebook captures fleeting light.
Speak plainly when the stakes are high.
Compare your work to yesterday, not to strangers.
Precision frees the mind to be playful.
A calm voice steadies a hurried room.
Action cures more doubt than endless theory.
Respect the clock, for it never walks backward.
Good design removes until only meaning remains.
Teach what you learn to understand it twice.
Small kindnesses stitch a community together.
Practice turns clumsy effort into smooth grace.
The clearest thinker welcomes honest questions.
Make room for wonder in the middle of routine.
A steady oar crosses the widest river.
True courage keeps moving with trembling hands.
Judge the harvest by the roots, not the leaves.
Clear writing is clear thinking made visible.
Silence often carries the finest reply.
Build systems that stay kind under pressure.
When the path forks, pick the one that teaches more.
A sharp eye notices what rush walks past.
Humility leaves space for tomorrow's lesson.
Promise slowly and deliver faithfully.
Every craft obeys rhythm before speed.
Hope is a lantern held high in fog.
Good habits save energy for creative leaps.
Listen to the quiet warning before the loud crash.
Honest feedback is a gift wrapped in plain paper.
The best time to plant shade was years ago; the next best time is today.
Do not mistake motion for meaningful progress.
A clear mind travels lighter than a crowded chest.
Let your standards shine through your work, not your boasts.
Even long journeys consist of ordinary footsteps.
Seek depth over noise whenever you choose.
A nimble spirit adapts without losing its core.
Craft takes time because rushing leaves seams.
Keep promises to yourself first of all.
Calmness is power kept in careful reserve.
Test your ideas in the world, not just in thought.
Share credit generously and own mistakes swiftly.
The morning hour pays double to the focused mind.
Clean rooms invite clear thought.
Good questions outlive quick answers.
A faithful friend speaks truth without cruelty.
Study the greats, then find your own voice.
Lightness of heart makes heavy loads bearable.
Balance ambition with quiet gratitude.
First make it work, then make it clear, then make it swift.
Discipline is remembering what you truly want.
What you practice daily becomes your natural voice.
A gentle boundary protects both sides.
Let curiosity guide the search and logic check the result.
Finish what you start before chasing new sparks.
Even stone yields to steady drops of water.
Character shines brightest when nobody watches.
A wise builder leaves room to grow.
Read old books to hear calm answers to modern storms.
Clear purpose turns noise into signal.
Patience with yourself unlocks patience with others.
Every setback carries a hidden map forward.
Travel light, observe closely, speak kindly.
The simplest explanation often survives the longest.
Keep learning so the world stays wide and bright.
`;

const TYPESCRIPT_TEXT = `export function clamp(value: number, min: number, max: number): number {
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

export function lerp(start: number, end: number, t: number): number {
  return start + (end - start) * clamp(t, 0, 1);
}

export function sum(values: number[]): number {
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    total += values[i];
  }
  return total;
}

export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return sum(values) / values.length;
}

export function maxValue(values: number[]): number {
  let best = -Infinity;
  for (const item of values) {
    if (item > best) best = item;
  }
  return best;
}

export function minValue(values: number[]): number {
  let best = Infinity;
  for (const item of values) {
    if (item < best) best = item;
  }
  return best;
}

export function unique<T>(items: T[]): T[] {
  const seen = new Set<T>();
  const result: T[] = [];
  for (const item of items) {
    if (!seen.has(item)) {
      seen.add(item);
      result.push(item);
    }
  }
  return result;
}

export function chunk<T>(items: T[], size: number): T[][] {
  if (size <= 0) throw new Error("Chunk size must be positive");
  const groups: T[][] = [];
  for (let i = 0; i < items.length; i += size) {
    groups.push(items.slice(i, i + size));
  }
  return groups;
}

export function range(start: number, end: number, step = 1): number[] {
  const out: number[] = [];
  for (let value = start; value < end; value += step) {
    out.push(value);
  }
  return out;
}

export function dotProduct(a: Float32Array, b: Float32Array): number {
  let acc = 0;
  for (let i = 0; i < a.length; i++) {
    acc += a[i] * b[i];
  }
  return acc;
}

export function softmax(logits: number[]): number[] {
  const peak = maxValue(logits);
  const exps = logits.map((x) => Math.exp(x - peak));
  const denom = sum(exps);
  return exps.map((e) => e / denom);
}

export function relu(x: number): number {
  return x > 0 ? x : 0;
}

export function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

export function binarySearch(sorted: number[], target: number): number {
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] === target) return mid;
    if (sorted[mid] < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

export function groupBy<T, K extends string>(
  items: T[],
  keyFn: (item: T) => K
): Record<string, T[]> {
  const map: Record<string, T[]> = {};
  for (const item of items) {
    const key = keyFn(item);
    if (!map[key]) map[key] = [];
    map[key].push(item);
  }
  return map;
}

export function debounce<T extends (...args: unknown[]) => void>(
  fn: T,
  delayMs: number
): (...args: Parameters<T>) => void {
  let timer: ReturnType<typeof setTimeout> | null = null;
  return (...args: Parameters<T>) => {
    if (timer !== null) clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delayMs);
  };
}

export interface Point {
  x: number;
  y: number;
}

export function distance(a: Point, b: Point): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy);
}

export function midpoint(a: Point, b: Point): Point {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

export function normalizeVector(vec: number[]): number[] {
  const norm = Math.sqrt(sum(vec.map((x) => x * x)));
  if (norm === 0) return vec.map(() => 0);
  return vec.map((x) => x / norm);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const normA = Math.sqrt(sum(a.map((x) => x * x)));
  const normB = Math.sqrt(sum(b.map((x) => x * x)));
  if (normA === 0 || normB === 0) return 0;
  let dot = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }
  return dot / (normA * normB);
}

export class Stack<T> {
  private items: T[] = [];

  push(item: T): void {
    this.items.push(item);
  }

  pop(): T | undefined {
    return this.items.pop();
  }

  peek(): T | undefined {
    return this.items[this.items.length - 1];
  }

  get size(): number {
    return this.items.length;
  }

  isEmpty(): boolean {
    return this.items.length === 0;
  }
}

export class Counter<T> {
  private counts = new Map<T, number>();

  add(item: T, amount = 1): void {
    const prev = this.counts.get(item) ?? 0;
    this.counts.set(item, prev + amount);
  }

  get(item: T): number {
    return this.counts.get(item) ?? 0;
  }

  mostCommon(limit = 5): Array<[T, number]> {
    return Array.from(this.counts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit);
  }
}

export function mapValues<V, R>(
  record: Record<string, V>,
  fn: (value: V, key: string) => R
): Record<string, R> {
  const out: Record<string, R> = {};
  for (const key of Object.keys(record)) {
    out[key] = fn(record[key], key);
  }
  return out;
}

export function isPalindrome(text: string): boolean {
  const clean = text.toLowerCase().replace(/[^a-z0-9]/g, "");
  let left = 0;
  let right = clean.length - 1;
  while (left < right) {
    if (clean[left] !== clean[right]) return false;
    left += 1;
    right -= 1;
  }
  return true;
}

export function capitalize(text: string): string {
  if (text.length === 0) return "";
  return text[0].toUpperCase() + text.slice(1).toLowerCase();
}

export function fibonacci(n: number): number[] {
  if (n <= 0) return [];
  if (n === 1) return [0];
  const seq = [0, 1];
  for (let i = 2; i < n; i++) {
    seq.push(seq[i - 1] + seq[i - 2]);
  }
  return seq;
}

export function flatten<T>(nested: T[][]): T[] {
  const out: T[] = [];
  for (const group of nested) {
    for (const item of group) {
      out.push(item);
    }
  }
  return out;
}

export function zip<A, B>(first: A[], second: B[]): Array<[A, B]> {
  const len = Math.min(first.length, second.length);
  const out: Array<[A, B]> = [];
  for (let i = 0; i < len; i++) {
    out.push([first[i], second[i]]);
  }
  return out;
}
`;

export const BUILT_IN_CORPORA: Record<Exclude<PresetId, "custom">, BuiltInCorpus> = {
  shakespeare: {
    id: "shakespeare",
    label: "Shakespeare",
    tagline: "Plays, soliloquies, and sonnets",
    samplePrompts: ["To be, or not", "ROMEO:\n", "All the world", "Shall I compare"],
    text: SHAKESPEARE_TEXT,
  },
  proverbs: {
    id: "proverbs",
    label: "Proverbs",
    tagline: "Short aphorisms and maxims",
    samplePrompts: ["A quiet mind", "Patience ", "Clear ", "Every "],
    text: PROVERBS_TEXT,
  },
  typescript: {
    id: "typescript",
    label: "TypeScript",
    tagline: "Functions, types, and algorithms",
    samplePrompts: ["export function ", "export class ", "const ", "function clamp"],
    text: TYPESCRIPT_TEXT,
  },
};

export const MODEL_SIZE_PRESETS = [
  {
    id: "micro",
    label: "Micro",
    description: "Fastest in-browser training",
    nLayer: 2,
    nHead: 2,
    nEmbd: 32,
    blockSize: 48,
  },
  {
    id: "small",
    label: "Small",
    description: "Balanced quality & speed",
    nLayer: 2,
    nHead: 4,
    nEmbd: 64,
    blockSize: 64,
  },
  {
    id: "medium",
    label: "Medium",
    description: "Richer capacity, slower steps",
    nLayer: 3,
    nHead: 4,
    nEmbd: 64,
    blockSize: 64,
  },
] as const;
