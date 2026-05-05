"""
CSE 528 — Realistic Mock Dataset Generator
Generates a convincing synthetic dataset for testing without real data.
~2000 examples with varied toxic/non-toxic content.
"""

import pandas as pd
import random
import os

def generate_realistic_dataset(n_samples: int = 2000, seed: int = 42, output_path: str = "data/train.csv"):
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    toxic_templates = [
        "You are a complete {insult} and everyone hates you.",
        "I {threat} you and your entire family.",
        "All {group} people are {insult2} and should be removed.",
        "Go {action} yourself, nobody wants you here.",
        "You stupid {insult}, can't you do anything right?",
        "I hope you {bad_thing} soon.",
        "People like you make me sick, you {insult}.",
        "You are worthless and a waste of space.",
        "Shut up you {insult}, nobody asked you.",
        "You disgust me, get out of here you {insult}.",
        "This {group} is destroying everything good.",
        "I {threat} anyone who disagrees with me.",
        "You are mentally ill and need to be locked up.",
        "Go back to where you came from, we don't want {group} here.",
        "You are a liar and a {insult}, everyone can see it.",
        "Nobody likes you, just {action} already.",
        "You {group} people are all the same, disgusting.",
        "I will make sure you regret this, {threat}.",
        "You are a {insult} and deserve everything bad coming to you.",
        "Stop breathing our air, you worthless {insult}.",
    ]

    non_toxic_templates = [
        "I really enjoyed reading your article about {topic}.",
        "Could you please explain how {topic} works in more detail?",
        "I disagree with your point about {topic}, but I respect your perspective.",
        "The research on {topic} is quite interesting and has many implications.",
        "Have you considered the alternative approach to {topic}?",
        "I think we can find common ground on {topic} if we discuss it openly.",
        "This documentary about {topic} was incredibly well-made.",
        "The latest developments in {topic} are quite promising.",
        "I appreciate your effort in explaining {topic} so clearly.",
        "Can you recommend any books on {topic}?",
        "The statistics on {topic} are surprising but make sense in context.",
        "I've been studying {topic} for years and find it fascinating.",
        "Your analysis of {topic} raises some important questions.",
        "Let's approach {topic} from a different angle and see what we find.",
        "The history of {topic} is more complex than most people realize.",
        "I would love to learn more about {topic} from your perspective.",
        "This paper on {topic} presents some compelling evidence.",
        "What are your thoughts on the recent changes in {topic}?",
        "The community around {topic} has been very supportive and helpful.",
        "I think {topic} is one of the most important issues of our time.",
    ]

    insults = ["idiot", "moron", "fool", "imbecile", "clown", "loser", "creep"]
    threats = ["hate", "despise", "will report", "am done with"]
    groups = ["those", "these", "certain", "some"]
    actions = ["leave", "stop", "quit", "go away"]
    bad_things = ["fail", "lose", "regret this", "face consequences"]
    insults2 = ["awful", "terrible", "the worst", "pathetic"]
    topics = [
        "climate change", "artificial intelligence", "machine learning",
        "renewable energy", "public health", "education reform",
        "space exploration", "quantum computing", "economics",
        "philosophy", "psychology", "neuroscience", "history",
        "democracy", "urban planning", "biodiversity", "nutrition",
        "software engineering", "data privacy", "blockchain"
    ]

    records = []
    n_toxic = n_samples // 2
    n_non_toxic = n_samples - n_toxic

    # Generate toxic examples
    for _ in range(n_toxic):
        template = rng.choice(toxic_templates)
        text = template.format(
            insult=rng.choice(insults),
            insult2=rng.choice(insults2),
            threat=rng.choice(threats),
            group=rng.choice(groups),
            action=rng.choice(actions),
            bad_thing=rng.choice(bad_things),
        )
        records.append({"comment_text": text, "toxic": 1})

    # Generate non-toxic examples
    for _ in range(n_non_toxic):
        template = rng.choice(non_toxic_templates)
        text = template.format(topic=rng.choice(topics))
        records.append({"comment_text": text, "toxic": 0})

    rng.shuffle(records)
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} examples → {output_path}")
    print(f"Toxic: {df['toxic'].sum()} | Non-toxic: {(df['toxic']==0).sum()}")
    return df

if __name__ == "__main__":
    generate_realistic_dataset()
