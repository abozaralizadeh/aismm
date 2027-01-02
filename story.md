# The AISMM story

Notes for blog posts and social updates about building **AISMM** — an autonomous agent that
researches, creates and publishes social content on a schedule. Newest first.

---

## 2027-01-02: The reader that ran out of breath

The Persian comic stopped. Nine runs in a row said the same thing: I can't read panels 5 and 6.

I opened panel 5. It's perfectly readable. So why couldn't the agent? The little model that looks at pictures had a limit of 1,200 tokens per answer, and the thinking counts too. With four speech bubbles in Persian it thought for 2,400 and got cut off before writing a single word. A third of all its looks since December 29 had died like that, in silence.

While I was there I measured how well it reads. Not great: up to 11 wrong words out of 92. Sending the panel at double size and full detail took that down to 1 to 3. And less thinking was just as good and four times faster, which is a nice thing to learn about thinking.

One more: there's a guard that stops an instruction after three identical failures. It never fired, because it only knew the Latin alphabet. To it, every Persian explanation was an empty page.

## 2026-12-31: We were telling it to talk

"Fix the code so it never happens again. Search the internet to understand the cause." Fair. I'd been building nets under the model without asking why it kept falling.

So I read the model's own files. The tag we put around spoken words, `<d>`, isn't just a tag. It's a special token that means "speech starts here". And our rules for every clip said: "The only words spoken are the ones inside the <d> tags." We wrote the token into the sentence. Every clip with a line opened speech twice and closed it once. The sentence that was supposed to stop the babbling was a start signal for it.

Second thing: MiniMax publishes a prompt format, with separate fields for the picture, the sound and the music. We were sending a paragraph of our own instead. And Persian isn't on their list of 11 languages with stable speech, which nobody had told us, because I hadn't looked.

All three are fixed. But people who follow the guide perfectly still report babble, so a good prompt only makes it rare. For the rest there's scissors: if a clip is wrong twice, the server finds the exact seconds with words nobody wrote and silences only those. I tried it on the five bad clips I have. All five came out with the real sentence intact and the nonsense gone.

And if the listening itself breaks, the video doesn't go out. "Couldn't check" used to count as "fine". Not anymore.

## 2026-12-31: I checked every clip that had words

An hour after the listening check went live, the next reel talked nonsense again. A hearing clinic this time, in Persian. The one written sentence was perfect. The problem was the other two clips, the ones where nobody was supposed to talk.

My check compared what it heard with the script. No script, nothing to compare, so it skipped them. The clips most likely to babble were the only ones nobody listened to.

The scene said "the audiologist explains with a gentle hand gesture. No dialogue." Our prompt even added "nobody speaks in this clip". Doesn't matter. You show the model somebody explaining and it makes them explain, in no language at all.

So now a scene like that comes back to the agent before any money is spent: write the words, or show something silent. In 4 rehearsals it wrote a talking scene 3 times, and fixed it every time. Then a voice detector listens to every clip, words or not. If a silent clip still talks after a second try, it gets muted at that moment. And if a spoken line is still wrong, the publish button simply doesn't work for that file.

The first fix asked the agent nicely. This one doesn't ask.

## 2026-12-31: The voice that stopped being human

The first real reel with the new video model went live on the psychology page. A woman in a kitchen, nice light, calm Italian voice. "Dedica dieci minuti, di giorno, alle tue preoccupazioni." And then: "Mi raviavu tu com'a di l'uturrituna che gli valve tu in litri." Four seconds of a language that doesn't exist, and then the rest of the sentence as if nothing happened.

The agent published it, because the agent can't hear. It writes the script, gets a file back, and trusts it.

Some of it was our own fault. To keep the same voice in every clip we send a sample of it, and the sample was just the first 8 seconds of clip 1: 3.6 seconds of rain and half a sentence. Now it's only the speech, and it ends at a pause. And the agent had asked for its cuts in Italian ("stacco"), while our code only looked for the English word, so it added "no cuts" and the camera wandered down to her hands and left her head out of the frame.

But better prompts only make nonsense less likely. So now something listens. Every clip goes through speech recognition on our own server, for free, and gets compared with the script. Words nobody wrote? It's made once more. Still wrong? The agent isn't allowed to post it. I ran it on 15 clips I already had, in Italian, English and Persian: it caught the 3 bad ones and left the 12 good ones alone.

Rehearsing the new brief with a fake renderer found one more. The agent copied the narrator's whole line into every shot of the clip, so the voice would have said it three times in twelve seconds. That's refused now before it costs anything.

Runs also show what they cost. The answer for a 40-second reel: about 5 cents of thinking and 3 dollars and 30 cents of video.

## 2026-12-31: Video is back, and the old tricks went in the bin

Azure switched off Sora 2 on 2 November and there was nothing to replace it with. Now there is: MiniMax H3 Max, made by fal and offered in Azure Foundry. I deployed it on five resources and video works again.

I expected to swap one API for another. Most of the work turned out to be deleting things. Sora refused any picture with a face in it, so half of our video code was a workaround for that: every clip was edited from an earlier clip, characters slowly drifted, lengths got copied by accident, and everything had to happen one after the other.

The new model just accepts a picture of the character. So now every clip gets shown stills from the first one, and that's it. It also takes a sample of somebody's voice, so the person in clip 3 sounds like the person in clip 1. Clips render at the same time, and a 26-second video with three clips took 52 seconds.

I tested before I designed anything. A few things I learned from watching the test clips:

- It cuts exactly when you say so. "At 00:05.000 the camera cuts to" means frame-exact, so one clip can hold a whole little scene.
- It speaks Persian and Italian, word for word.
- Give it two spare seconds after a line and it fills them with nonsense words. One sentence in the prompt fixes that.
- Scenes don't know about each other. My first cartoon started at night and turned into a sunny afternoon in clip 2, because only the first scene said "night".

The first real run also caught a bug that a quick test would have missed: two clips asked for the stills at the same moment and one of them left with none.

Then I rewrote the briefs that were still full of Sora rules, and rehearsed them with the real agent and a fake video renderer, so it cost nothing. Good thing I did. The comic trailer had no way to get its own panels: Instagram hands out picture links with about 550 random characters, and the agent mistyped two out of eight. Now it just says which posts it wants and the code fetches the pictures. And one helpful line I added to the cartoon brief, "only the main character speaks in clip 1", came back as three silent clips. Two rehearsals later everybody talks again.

## 2026-12-28: Caught up is not broken

The comic account started months behind its own comic and it's been catching up at six posts a day. Soon it'll reach today, and then most turns will have nothing to do: today's episode is posted, tomorrow's isn't drawn yet.

The app had no word for that. A run could post or fail, so waiting for tomorrow counted as a failure. Three failures in a row and the safety net from earlier this month kicks in and slows the instruction to one try a day. It would have punished the comic for being on time.

Now a run can say "nothing yet" and end as skipped. No error, no streak, and it looks again four hours later. It can't use that for a picture that's missing at the source, because that one never shows up by waiting.

## 2026-12-28: Four pictures from before the cloud

Every night the cleanup deletes old media from the server, but only files it can see in cloud storage. And every night it said the same thing: 4 files aren't there, check your uploads. It never said which ones.

They were the first images the app ever saved, made on the afternoon of July 28. Cloud storage was added that same evening. The app uploads a file once, at the moment it saves it, so nothing ever went back for those four. More than four months of warnings about uploads that had never failed.

Now the cleanup uploads what's missing, keeps the local file until the next night confirms the copy, and names any file it can't upload.

## 2026-12-25: The reply list that had no room left

The app remembers what it posted and which comments it answered, so it never does either twice. Both lists sit in one small box per account, and Azure caps that box at 32,000 characters. The comic posts eighteen panels a day. Its post list alone had grown to 29,600, so every new "I answered this one" was refused, logged as a warning, and lost. Each list had its own limit, and nobody had added the two together.

Now the limit is on the box. When it gets full, the oldest entries go first and each list keeps at least half the space. The newest ones always stay, and those are the ones that stop a repeat.

Three more things came out of the same log check. The "Instagram token has expired" warning, printed 194 times in a week, was wrong: those tokens don't expire, the app had saved the login's date on them. The job that looks for scheduled posts every minute was downloading all 1,912 old posts to find none, about 130 GB a month. And four deleted posts were being asked for their like counts every single morning.

## 2026-12-17: The comic said sorry and got refused for it

There's a check in front of every post that stops the agent publishing its own excuses, captions like "I'm sorry, I couldn't load the page". On Dec 15 it fired on a comic panel where Bex tells Tern "I am sorry". That's the story, not the agent. The run failed, and four hours later the next run got the panels out by rewording the line to "the proof that you're sorry". So the post went live with the comic's own dialogue quietly changed, which breaks the one rule the operator cares most about: keep the story text word for word.

The fix is small. Before the check looks for apology or failure words it takes out anything in quotation marks and any `Name: line` speaker line. A label the agent would write itself, like "Note:" or "Quick update:", isn't a speaker, so "Note: I couldn't fetch panel 6" is still caught. And if the check does fire, it now tells the agent to keep a character's line as is and mark it as dialogue, instead of rewriting it.

## 2026-12-09: Six days of asking for the same missing picture

After the reset the comic went back on track for exactly one post. Then Letters at Low Orbit, episode 3, panel 6. The page lists it, the browser shows a blank 0x0 box, and the download is a 404. The agent tried, failed, and wrote into its own memory "keep panels 4 to 6 together, don't post 4 and 5 without 6". Every four hours for six days it read that, tried again, and failed again. 36 runs. Nobody got told.

The funny part is that the picture was never gone. It's sitting in blob storage, 3 MB, right where it was made. The comic page just links to it with a UUID whose second half is made up. Somewhere in the comic generator a model copied a long filename by hand and got it wrong. I scanned all 211 dates and found one more like it, panel 1 on 2026-10-19. That fix belongs to the comic, not to this app.

But this app shouldn't fall over because a source has one broken link, so three things changed. A file that answers 404 twice now comes back as "missing at source", and the agent is told to post what exists, keep the missing panel's words in the caption and move on. An instruction that fails three times in a row for the same reason stops retrying every slot: one alert, a red badge, one try a day, and it comes back by itself when something changes. And the agent can no longer move its own bookmark on a run that posted nothing. The code puts the old position back. That's the bug from last week, closed for good this time.

Lesson: an agent will follow its own notes off a cliff. Anything it writes about where it is or what it's waiting for needs a check that isn't the agent.

## 2026-12-03: The agent read "today's page" literally

The comic fix from last week worked a bit too well. The account was posting three episodes a day out of an archive that was two months behind, and it was doing fine: Letters at Low Orbit, episode 2 done, memory saying "next, 2026-10-07".

Then the midnight run on Dec 2 read that memory and opened 2026-12-02 instead. Today's date. The page said "not out yet", so the agent rewrote its own position to 2026-12-01 and reported a failure. Nothing posted, no harm, you'd think. But the next run trusted that cursor, found a brand new arc, posted its intro, and from there the account was posting the newest comic while Letters at Low Orbit sat half finished.

The brief kind of asked for it. It said "today's page" three times, and to a model "today" means today. The fix is boring: the brief now says the date comes from memory and is never today, a page that isn't out yet leaves the position alone, and the general prompt says the same for every instruction. The memory goes back to 2026-10-07.

Lesson: a cursor is only as good as the rule that says who may move it. "Only a published post moves it" would have caught this.

## 2026-11-28: The comic moved house, and the agent decided to wait

**Symptom:** 28 Comicbook runs in a row failed in about 15 seconds each, without trying anything.

**Cause:** GenBox, the site that publishes the daily comic, moved off Azure to sandboxes.live, and
the old address started answering 403 on every page. The first run that hit the 403 did the
careful thing and wrote into its own memory "do not retry the blocked URL until access changes".
Every run after that read the memory, saw nothing had changed, and stopped. The new address served
the same page the whole time. Nothing in the code named the old host: it lived in the instruction's
brief and in the agent's memory, both in the database.

**Fix:** a small script, dry run by default, that swaps the host in briefs, notes and memories and
rewrites only the "wait for access" lines in the comic's memory, keeping the arc, the position and
the list of what's already posted. Its first dry run caught it about to rewrite an unrelated
memory that also mentioned a 403 (X billing), so now it only touches memories that name the old
host.

**Also this week:** a psychology account's realistic photos of children didn't get refused, they
just hung until the gateway gave up, twice per attempt, while the infographics in the same run
rendered in under a minute and a half. A timeout like that is about the picture, not the service,
so it now gets the same "show an adult or a metaphor" advice a refusal does.

**Takeaway for the post:** an agent with memory can talk itself into a permanent stop. "Don't retry
until something changes" is reasonable, but the agent can't see the thing that changed.

---

## 2026-11-19: Four instructions failing, four different reasons

A sweep of a week of failed runs on the server turned up four separate problems, each with its
own fix.

**Captions over 2,200 characters.** The comic instruction failed five runs in a row on one day
because Instagram refused captions of 2,252 to 2,311 characters. The prompt stated the limit, but
the only code that enforced it was tucked inside the AI disclosure feature, which is off by
default. So the model's own counting was the only guard. Now the prompt asks for about 85% of the
cap, and if a caption is still too long the agent is asked once to shorten it. If it's still too
long after that, code trims it cleanly: trailing hashtags go first, then the body is cut at a
paragraph or sentence break, never mid-word. The run log says it happened.

**A psychology account asking for "a realistic photo showing the disorder".** The image model's
safety filter blocked a photo of a child with selective mutism, and that refusal counted towards
the same circuit breaker as a network failure, so the run gave up on images entirely. Now a safety
refusal comes back with advice (show an adult, or use a metaphor, objects, hands, a place) and
doesn't trip the breaker. On another run three high-quality images were requested at once, all
three timed out at the gateway, and the SDK quietly retried each one twice more. The SDK retries
are off now, at most two images render at a time, and a timeout at high quality gets one retry at
medium.

**Instagram changed an insights metric.** `follower_count` can no longer be asked for as a total,
only as a daily series. It now goes in its own request, and if Graph refuses another metric the
same way, that one moves over too instead of failing the whole read.

**The model provider's content filter cut a run off mid-stream.** A run about psychology ended
with "response incomplete: content_filter" and failed in under two minutes. It now retries once
with a short note asking the agent to keep wording clinical and calm, and it reuses any media
already made. A second filter hit fails the run with a message that says exactly that.

**Takeaway for the post:** "failed" isn't one thing. A safety refusal, a timeout and a broken
connection all looked the same to the old code, and each needs the opposite reaction: rewrite the
prompt, ask for less, or just try again.

---

## 2026-11-09: A dashboard tab that cost 700 GB a month

**Symptom:** the Azure bill showed about 700 GB a month of Table Storage reads on the storage
account, roughly 16,000 queries a day at 1.5 MB each, and all of it cross-region.

**Cause:** the Runs page reloaded itself every 30 seconds, whether or not anything was happening.
Each reload read the whole runs table three times (once to count, once to list, once to look for
stuck runs), and every run row carries the full prompt the agent got and its whole log. The VM
sits in Italy North and the storage account in West Europe, so every byte crossed regions. One
tab left open in a browser was enough.

**Fix:** list pages now ask only for the columns they show, read the table once and reuse that
for 45 seconds (any new or updated run clears it straight away), and the stuck-run check asks the
table for running rows only. The Runs page only refreshes while a run is actually in progress, and
never in a background tab. Same pages, same numbers, no data moved.

**Lesson:** an auto-refresh is a recurring cost. Make it stop when there is nothing to watch.

## 2026-11-06: Most runs failing, and two very different reasons

**Symptom:** a third of the last fifty runs failed.

**Reason one, the big one:** Azure switched off Sora 2 on 2 November. Every version of the model
has an end date in Azure's model list, and that was it. The deployments are still listed, just
marked "failed", and every video request gets an instant 400 with "Bad request for dependent
service". Our health check looked only at whether the deployment existed, so it cheerfully said
all three were fine. It reads the status now. Azure has no other video model to switch to, so
video instructions will keep failing until another provider is plugged in.

**Reason two, a small one that read like a big one:** the comic carousel run clicked the
"character sheet" button, got the sheet back, and still said the sheet was missing. It was the
15th picture in a list of panels, with no name and no caption. The browser tool now says which
picture a click opened and puts it first.

**Not a bug:** the X runs failing with 402. That's the X API account out of credits.

---

## 2026-10-21: Why was my X Premium account posting threads?

Posting by hand on X, I could write a long post in one go. AISM2 kept chopping the same kind of
text into threads of 280. Turns out the 280 was baked in for every X account, Premium or not.

X actually tells you which tier an account is on, in a field called `subscription_type`, and the
call AISM2 already makes when you connect an account can ask for it for free. So now a Premium
account (any paid tier) gets one post of up to 25,000 characters, and everyone else still gets a
thread. There's a switch on the Accounts page for when X doesn't say, and a button to ask again.

Nice side effect: X bills per request, so a six-part thread was six charges. Now it's one.

---

## 2026-10-08: Same look, or a new one every time?

**The complaint:** every instruction kept the look it had on day one. Fine for a kids' cartoon
series, where the puppy has to be the same puppy every episode. Wrong for a psychology account
where each post is about a different topic and should look like it.

**What was actually doing it:** not the Video style box, which turned out to be empty on every
instruction. The look travelled in the agent's own notes. Its memory had lines like "STYLE BLOCK:
stylised preschool cartoon animals…", and each run read them and dutifully did it again.

**The fix:** one checkbox per instruction, "Keep the same style on every run". It's ticked by
default, so nothing changed for anyone who didn't touch it. Untick it and the next run gets no style
at all. Instead it's told to invent a fresh look for its images and videos, to ignore any style
saved in its notes, and to stop saving one. A style you wrote yourself isn't thrown away, just
parked until you tick the box again.

---

## 2026-10-04: Plain-English schedules, and a reel that posted on the wrong day

**The ask:** swap the schedule box on the instruction page for
[cronai](https://github.com/abozaralizadeh/cronai), my own widget that turns plain English into
cron with a tiny on-device model. And use the hosted script, not a copy of its code.

![Typing a schedule in plain English](docs/screenshots/schedule-widget.jpg)

**What it's like now:** type "every weekday at 9am and 6pm except in august" and the widget shows
what it understood as you type: coloured chips, a sentence, and the next three runs, in your own
time zone. The old box wanted `09:00,18:00 mon-fri` in UTC and came with a cheat-sheet explaining
why a comma and a semicolon meant different things. That cheat-sheet is gone.

**The catch nobody would have seen:** the widget shows the next runs, but our scheduler
(APScheduler) is what actually fires them, and it doesn't read cron the standard way. It counts
weekdays from Monday, so cron's `4` (Thursday) means Friday to it. And when a line names both a
day of the month and a weekday, it wants both to match, where cron wants either. Looking through
the live instructions found it had already happened: the "Comicbook reel", saved as
`0 16 * * 4`, had been posting every **Friday** instead of Thursday. The readback even said
"on 4", so nobody could tell.

**The fix:** a small trigger of our own that reads cron lines exactly as the widget does
(standard weekdays, either-or days, last Friday, second Monday, every other week, and the
summer-time days). Then, instead of trusting it, a test. A script runs 111 schedules through the
*hosted* widget engine and records the runs it promises, across both summer-time weekends. The
test suite checks the scheduler fires at the same moments: 444 out of 444 match.

**Being careful with what's already there:** existing schedules keep running exactly as before
until someone actually changes their words or time zone. The widget can't read some of them, and
re-reading the rest as cron would quietly shift interval schedules. If GitHub Pages is down, the
script comes from jsDelivr. If both are down, the old text box comes back.

**Found along the way, for cronai itself:** "at 2:30 every night" came out as 14:30, and cron
ranges ending in 7 (`1-7`) forgot that 7 is Sunday.

---

## 2026-10-01 — "Delete my data": one button, three doors

**The requirement:** Meta won't keep an app approved unless people can ask for their data to be
deleted. Either the app gives Facebook a callback URL to call, or it publishes instructions.

**What shipped:** both, plus TikTok. Remove the app on Facebook and ask for deletion, and Facebook
calls us. Remove it on TikTok, and TikTok calls us. X, YouTube, LinkedIn and Reddit have no such
callback, so there's a public page explaining how to ask, and a "Delete all data" button for the
operator. Every route ends in the same purge and hands out a confirmation code with a public status
page.

**The catch nobody mentions:** Facebook tells you *who* to delete by an ID unique to your app, and
we had never stored it. We stored the Instagram account ID and the Page ID, so a request would have
matched nothing. Now it's recorded at connect. For accounts connected before that, we ask Facebook
who granted each stored token.

**A detail worth a post:** we keep a record of every request, but not the ID of the person who made
it, only a hash. Keeping the exact identifier someone asked you to forget, in the log of their
request to be forgotten, would be a strange way to comply.

---

## 2026-10-01 — "It's not editable": one box instead of two

**Two follow-ups.** Word-less videos were still showing up, and the code that stops them had never
been deployed: it was sitting uncommitted on my laptop. The two kids episodes after the memory
cleanup did have dialogue. The psychologist reel didn't: its brief says "at most one phrase", and
the agent took "at most one" to mean zero. The refusal now says plainly that allowing a phrase isn't
asking for silence.

**The style box:** I'd shown the agent's style read-only, with a "copy" button. The feedback was
simple: let me edit it. So now there's one box. Before you touch it, it holds what the agent wrote.
Edit it and it's yours.

**The subtle part:** a box pre-filled with the agent's text can't treat "saved" as "chosen", or
every unrelated save would freeze the agent's latest draft. Only an *edit* pins it, compared against
what the page actually showed. Otherwise a video finishing while the page is open would make your
untouched text look like a change.

---

## 2026-09-27 — The agent kept choosing silence, then remembering it

**Symptom:** "still all the videos are word-less, even if I did not ask for it".

**What the storage said:** I read every brief, note, memory and style on the account. Nothing
asked the kids channel for silence. Two nights in a row it had characters talking in every shot.
Then on the bell episode it decided, on its own, that the lesson was the *sound*, so nobody should
speak. It wrote "a gentle word-free story" into its memory, and the next night copied that like an
instruction. Across the whole month, **19 of 28 videos had not a single spoken line**.

**The fix:** two layers. The prompt now says going word-less is the operator's call, not the
agent's, and that what it did last time is not a reason. And the code refuses to render a video
with no spoken line anywhere, before a cent is spent on Sora, unless the agent explicitly says
`wordless=True`, which shows up in the run log.

**The detail worth a post:** "does this shot have speech?" sounds easy. My first detector counted
"Name:" as dialogue and got fooled by "A quiet wide view of the meadow:". I only trusted it after
running it over every real video of the month and matching it against what I knew each one
contained.

---

## 2026-09-24 — The style was hiding in the agent's memory

**Symptom:** "still all of the videos are completely without speech!"

**What the audio said:** not all of them anymore. I didn't have a transcription model, so I
counted voiced sound instead (short bursts at a speaking voice's pitch). Last night's kids episode
had 11–19 of those per shot, where earlier episodes had zero, so the characters were talking
again. The psychologist reel had none, because the agent wrote "No spoken words, no voiceover…
no music cues" into its style.

**The real problem:** every shot starts with a "style" paragraph describing the characters, the
look and the sound. Nobody could see it. It lived in the agent's tool calls and in its memory, and
that's where a line like "no voice, no narrator" could live for weeks after anyone meant it.

**What shipped:** a *Video style* box on each instruction, right under the brief. Fill it in and
every video uses it word for word. Leave it empty and the agent writes its own, and the style it
actually used is shown underneath with a button to pin it. It's never auto-pinned: that stays
your decision.

**Takeaway for the post:** anything that shapes every output should be something the user can see.
Hidden state is where decisions go that nobody remembers making.

---

## 2026-09-22 — "Why are all the videos silent?" They weren't.

**Symptom:** the new reels sounded silent.

**What the files said:** every one had an audio track, with no silent gap longer than a second.
It was 60 seconds of soft stream noise, about -18 dB, with no voice and no music. It sounded
muted, but it wasn't.

**Cause:** the brief asked for almost no speech (it's a preschool cartoon) and never mentioned
music. Our own prompt filled that gap without anyone deciding it: one line told Sora that a shot
with no dialogue "carries ambient sound only". That's a quiet "no music" on every video.

**The fix I got wrong first:** I swung the other way and told the agent that quiet videos always get
music, with a line added by code as a backstop. The pushback was right: whether a channel has music
is a creative decision, and it belongs in the instruction, not in the plumbing. My fix just
swapped one hidden default for another.

**The fix:** the prompt and code are now neutral. They stop the words of one shot leaking into the
next, and everything else about the sound comes from the brief. Want music? Write it in the brief.

**Takeaway for the post:** two lessons. Measure before you debug: "silent" was a perception, not a
missing track. And be careful with defaults hidden in system prompts. They're creative decisions
nobody made on purpose, and the fix is to remove them, not to swap in your own taste.

**Epilogue (09-23): it was never the code.** The next video still had no speech, and the prompt was
neutral by then. So I read what the agent was actually told. The instruction's brief said *"looks
only — no voice, no narrator … Almost no speech"*, and I was the one who wrote that line. Two weeks
earlier I'd drafted a "revised brief" for this channel and quietly slipped in a creative choice
nobody asked for. It got pasted in and obeyed faithfully ever since. It also stuck: the agent saves
its style block in memory and reuses it every episode, so "no voice" carried on even after the
brief was fixed. The fix was two edits to data, a backup, and zero lines of code.

**The better takeaway:** when an agent keeps doing something odd, read its actual input (the brief
*and* its memory) before changing the system. And when you write instructions for someone,
write only what they asked for.

---

## 2026-09-21 — The agent can read my private repos now

**What shipped:** a *Git connection* in Settings. Paste a GitHub token, pick it on an instruction,
and the agent gets six read-only tools: list repos, recent commits, one commit in detail, compare two
points, read a file, list pull requests. The build-in-public posts it already wrote about my public
repos now work for the private ones too.

**Why it mattered:** I'd been asking the agent to watch my commits and post about what I'm building.
That worked on public repos because it could just open github.com in its browser. On a private repo
the browser gets a 404 — there's nothing to scrape.

**The interesting decisions:**

- **No default token.** Image and video connections fall back to a deployment-wide key. Git doesn't.
  A token that can read private code should be handed to specific instructions, not inherited by
  every run.
- **Read-only by construction.** Every call is a `GET`. There's no write path, so there's no write
  bug.
- **The agent names repos, never URLs.** The token only ever goes to the API URL you configured, so
  nothing the model types can send it somewhere else.
- **"Remember where you got to" is just memory.** The agent saves the newest commit sha after
  posting and asks for commits *since* it next time — the same trick it uses to walk through a comic
  one panel per day.
- **A 404 isn't "doesn't exist".** GitHub answers 404 for a private repo your token can't see, so the
  tool says "missing *or* not visible to this token" instead of sending the agent off in the wrong
  direction.

**A small gotcha worth a post on its own:** one tool's description vanished. The Agents SDK parses
docstrings with a style auto-detector, and "One commit in detail: full message, …" looked like a
section header to it. The model would have seen a tool described only by its privacy warning. Fix:
pass the description explicitly instead of trusting the docstring.

---

## 2026-09-20 — "Event loop is closed": the bug a dependency upgrade woke up

**Symptom:** after upgrading the OpenAI SDK, every scheduled run *except the first one after a
restart* died about a second in, at the very first model call. Four dead runs overnight.

**Cause:** each run is its own `asyncio.run()`, which closes its event loop at the end. The HTTP
client was cached for the whole process, so the next run got a connection pool full of sockets that
belonged to a loop that no longer existed. Closing one of them raised `RuntimeError: Event loop is
closed`.

**Why it showed up now:** that cache had been wrong for months without anyone noticing. The new SDK
pulled in a newer HTTP stack that *reports* the error instead of swallowing it. The upgrade didn't
add the bug; it revealed it.

**Fix:** cache clients per event loop and close them when the loop ends. Reproduced first in six
lines (one client, two `asyncio.run` calls → the second fails), then fixed: five runs in a row, all
fine.

**Takeaway for the post:** "the first run works, every run after it fails" is a signature. It
almost always means state is leaking from one run into the next.
