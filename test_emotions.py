"""Comprehensive emotion test — runs all test phrases through the engine directly."""
from emotion_engine import detect_emotion

TESTS = {
    "Joy": {
        "Low": [
            "I'm glad we decided to take this route today.",
            "The coffee tastes particularly good this morning.",
            "It's a pleasant afternoon to sit by the window.",
        ],
        "Medium": [
            "I really appreciate the help you gave me earlier.",
            "That was a very thoughtful gift, thank you so much.",
            "I am so happy that our hard work is finally paying off.",
        ],
        "High": [
            "We did it! The project is a complete success!",
            "I am absolutely thrilled to share this wonderful news with you!",
            "This is the happiest day of my entire life, I'm over the moon!",
            "OH MY GOD! I can't believe it! This is the most incredible thing ever!",
        ],
    },
    "Sadness": {
        "Low": [
            "I think I'd prefer to stay in tonight.",
            "It's a bit disappointing that the event was rained out.",
            "I'm feeling a little bit lonely this evening.",
        ],
        "Medium": [
            "I'm sorry, but I don't think I can make it to the party.",
            "I really miss how things used to be between us.",
            "It hurts to know that we've grown so far apart.",
        ],
        "High": [
            "I'm finding it very difficult to stay positive right now.",
            "My heart is truly heavy with the weight of this loss.",
            "I feel completely hollow inside, like nothing matters anymore.",
            "I am utterly devastated... I don't know how I'm supposed to go on.",
        ],
    },
    "Anger": {
        "Low": [
            "I'd appreciate it if you didn't do that again.",
            "I'm starting to get a little bit annoyed with these delays.",
            "That was a very inconsiderate thing for you to say.",
        ],
        "Medium": [
            "I've asked you repeatedly to finish this task on time.",
            "This is becoming a serious problem that we need to address.",
            "I am extremely frustrated by your lack of communication!",
        ],
        "High": [
            "You have no right to treat people with such disrespect!",
            "This is absolutely unacceptable and I won't stand for it!",
            "I am livid! How could you be so incredibly incompetent?!",
            "GET OUT! I am finished listening to your lies! I am done!",
        ],
    },
    "Surprise": {
        "Low": [
            "Oh, I didn't see you standing there.",
            "I wasn't expecting the meeting to end so early.",
            "Did you really manage to finish that whole book today?",
        ],
        "Medium": [
            "Wait, is that actually the famous actor over there?",
            "Wow, I had no idea you were such a talented singer!",
            "I am genuinely shocked that they offered you the position!",
        ],
        "High": [
            "You're joking! There's no way that's actually true!",
            "What?! You're telling me we won the grand prize?!",
            "I am completely stunned! This is totally unexpected!",
            "UNBELIEVABLE! I am in total shock! How did this happen?!",
        ],
    },
    "Fear": {
        "Low": [
            "I'm feeling a little bit uneasy about this.",
            "Did you hear that strange noise coming from the hallway?",
            "I'm not sure if we should be out here this late.",
        ],
        "Medium": [
            "My heart is racing a little bit faster than usual.",
            "I have a very bad feeling about what's coming next.",
            "I'm actually quite scared of what might happen if we fail.",
        ],
        "High": [
            "Please, can we just leave? I'm really starting to panic.",
            "Something is very wrong here, I can feel it in my bones.",
            "I am absolutely terrified... I don't want to go in there!",
            "HELP! SOMEBODY HELP! I'M TRAPPED AND I CAN'T GET OUT!",
        ],
    },
    "Disgust": {
        "Low": [
            "The smell in this room is a bit unpleasant.",
            "I'm not a huge fan of the texture of this food.",
            "That was a rather distasteful joke to tell.",
        ],
        "Medium": [
            "I find his behavior to be quite unprofessional.",
            "Ugh, this place is much dirtier than I expected.",
            "I am genuinely repulsed by the way they treat their staff.",
        ],
        "High": [
            "That is absolutely sickening; how could anyone do that?",
            "I can't even look at it without feeling physically ill.",
            "It's revolting! The sheer greed on display is disgusting!",
            "GET THAT AWAY FROM ME! It's absolutely vile and I won't touch it!",
        ],
    },
    "Inquisitive": {
        "Low": [
            "Do you know what time it is?",
            "I wonder why they chose that specific color.",
            "Could you tell me a little bit more about your background?",
        ],
        "Medium": [
            "What do you think the best approach would be for this?",
            "I'm curious to know how this system actually works.",
            "How exactly did you manage to solve that complex problem?",
        ],
        "High": [
            "What are the long-term implications of this new policy?",
            "Can you explain the reasoning behind this specific design?",
            "I'm fascinated—what happens if we change this parameter?",
            "I MUST know! How did you discover the secret to this technology?!",
        ],
    },
    "Concerned": {
        "Low": [
            "Are you feeling alright today?",
            "I noticed you've been a bit quiet lately.",
            "Is there anything I can do to help you out?",
        ],
        "Medium": [
            "I'm a little bit worried about your safety on this trip.",
            "I think we should check in on them just to be sure.",
            "I am genuinely concerned about the direction of this project.",
        ],
        "High": [
            "Please be careful; the conditions out there are very dangerous.",
            "I'm deeply worried that we might not meet the deadline.",
            "I can't stop thinking about the risks involved in this plan.",
            "Oh no! Are you okay?! Somebody call an ambulance, quickly!",
        ],
    },
    "Neutral": {
        "Consistent": [
            "The meeting is scheduled for 10:00 AM.",
            "Please turn off the lights when you leave the room.",
            "The report contains fifty-five pages of data.",
            "Water boils at one hundred degrees Celsius.",
            "The train arrives at the station in ten minutes.",
            "I have attached the requested files to this email.",
            "The sky is mostly cloudy with a chance of rain.",
            "Please ensure your seatbelt is securely fastened.",
            "The library closes at nine o'clock this evening.",
            "Please refer to the manual for further instructions.",
        ],
    },
}


def main():
    # Header
    print(f"{'EXPECTED':<14} {'LEVEL':<12} {'DETECTED':<14} {'INTENSITY':>9}  {'MATCH':>5}  TEXT")
    print("-" * 120)

    stats = {"total": 0, "emotion_match": 0}

    for expected_emotion, levels in TESTS.items():
        for level, phrases in levels.items():
            for phrase in phrases:
                r = detect_emotion(phrase)
                detected = r.emotion
                intensity = r.intensity

                # Check if detected emotion matches expected category
                exp_lower = expected_emotion.lower()
                match = "✓" if detected == exp_lower else "✗"
                stats["total"] += 1
                if detected == exp_lower:
                    stats["emotion_match"] += 1

                short = phrase[:65] + ("..." if len(phrase) > 65 else "")
                print(f"{expected_emotion:<14} {level:<12} {detected:<14} {intensity:>9.3f}  {match:>5}  {short}")

        print()  # blank line between emotion groups

    # Summary
    acc = stats["emotion_match"] / stats["total"] * 100 if stats["total"] else 0
    print("=" * 120)
    print(f"TOTAL: {stats['total']} phrases | EMOTION ACCURACY: {stats['emotion_match']}/{stats['total']} ({acc:.1f}%)")


if __name__ == "__main__":
    main()
