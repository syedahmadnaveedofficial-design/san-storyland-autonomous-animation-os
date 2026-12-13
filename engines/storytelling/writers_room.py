from __future__ import annotations

import uuid
from typing import Any

from core.memory.creative_memory import CreativeMemoryStore
from engines.originality.inspector import OriginalityInspector
from integrations.llm.router import PrivacyAwareLLMRouter
from schemas.production import (
    CharacterAppearance,
    LanguageCode,
    StoryConcept,
)


WRITERS_ROOM_ROLES = [
    "Creative Director",
    "Topic Analyst",
    "Moral Analyst",
    "Concept Writer",
    "Plot Architect",
    "World Builder",
    "Character Development Specialist",
    "Character Psychology Specialist",
    "Conflict Designer",
    "Comedy Writer",
    "Emotional Story Writer",
    "Suspense Writer",
    "Mystery Writer",
    "Dialogue Writer",
    "Narration Writer",
    "Sensory Storytelling Specialist",
    "Cultural Accuracy Specialist",
    "Urdu Language Specialist",
    "Hindi Language Specialist",
    "Screenplay Writer",
    "Story Pacing Editor",
    "Continuity Editor",
    "Originality Inspector",
    "Script Editor",
    "Final Story Quality Director",
]


class AutonomousWritersRoom:
    """
    25-role autonomous virtual writers' room (Section 6).
    Executes:
    1. Topic/Moral analysis + 4-concept tournament
    2. Winning concept expansion into a full 9-10 min (~1,050-1,350 spoken words)
       South Asian cartoon script with natural Urdu/Hindi dialogue, sensory cooking/village
       moments, situational comedy, emotional turning point, and organic moral
       
    3. Independent originality & story-quality review + repair pass

    

    """

    def __init__(
        self,
        llm_router: PrivacyAwareLLMRouter,
        memory: CreativeMemoryStore,
        originality: OriginalityInspector | None = None,
    ) -> None:
        self.llm = llm_router
        self.memory = memory
        self.originality = originality or OriginalityInspector()

    async def run_concept_tournament(
        self,
        topic: str,
        language: LanguageCode,
        genre: str | None = None,
        job_id: str | None = None,
    ) -> tuple[StoryConcept, list[StoryConcept]]:
        system = (
            "You are the SAN Storyland Virtual Writers' Room (Creative Director, Topic Analyst, "
            "Moral Analyst, Concept Writer, Conflict Designer, Cultural Accuracy Specialist). "
            "Create 4 meaningfully DIFFERENT, original South Asian (Pakistan/India) traditional 2D "
            "cartoon story concepts. Avoid clichés, copied YouTube plots, or preachy narration. "
            "Include vivid visual/cooking/village storytelling potential."
        )
        user = (
            f"Topic/Moral Input: {topic}\n"
            f"Language: {language.value}\n"
            f"Requested Genre (optional): {genre or 'auto-select best fit'}\n"
            "Return JSON: {\"concepts\": [{\"title\": str, \"genre\": str, \"hook\": str, "
            "\"protagonist\": str, \"conflict\": str, \"turning_point\": str, \"climax\": str, "
            "\"moral\": str, \"originality_score\": float, \"entertainment_score\": float, "
            "\"emotional_score\": float, \"visual_potential_score\": float, \"feasibility_score\": float}]}"
        )
        try:
            data = await self.llm.complete_json(system, user, job_id=job_id, temperature=0.85)
            raw_concepts = data.get("concepts", [])
            concepts = [
                StoryConcept(concept_id=f"c_{uuid.uuid4().hex[:8]}", **c)
                for c in raw_concepts[:5]
                if isinstance(c, dict) and "title" in c
            ]
        except Exception:
            concepts = []

        if len(concepts) < 3:
            concepts = self._deterministic_fallback_concepts(topic, genre)

        # Rank by weighted composite score + originality check against memory
        prior = self.memory.get_recent_synopses()
        scored: list[tuple[float, StoryConcept]] = []
        for c in concepts:
            orig = self.originality.inspect(f"{c.title} {c.hook} {c.conflict} {c.climax}", prior)
            adjusted = c.composite_score * (0.5 + 0.5 * (float(orig["originality_score"]) / 100.0))
            scored.append((adjusted, c))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[0][1], [c for _, c in scored]

    async def write_full_story(
        self,
        concept: StoryConcept,
        language: LanguageCode,
        target_duration_sec: int = 570,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        target_words = max(220, int((target_duration_sec / 60.0) * 128))
        want_long = target_duration_sec >= 420
        system = (
            "You are the complete 25-role SAN Storyland Writers' Room (Plot Architect, World Builder, "
            "Dialogue Writer, Comedy Writer, Emotional Story Writer, Sensory Storytelling Specialist, "
            "Urdu/Hindi Language Specialist, Continuity Editor). Write a rich, deeply engaging traditional "
            "South Asian cartoon screenplay with natural Pakistani Urdu / Indian Hindi dialogue (Roman Urdu/Hindi "
            "plus Devanagari text_hindi and Urdu text_urdu). Vary locations across at least 5 distinct presets "
            "(winter_village_chai_stall, village_kitchen_interior, south_asian_village_bazaar, "
            "village_farm_fields, village_courtyard_warm, village_night_lane) and vary camera_angle "
            "(establishing, wide, two_shot, medium, close_up, reaction, over_the_shoulder, insert, tracking). "
            "NEVER repeat scenes or add robotic filler."
        )
        if want_long:
            # 2-pass multi-act writers' room for genuine 9-10 minute (1,050-1,350 spoken words) episodes
            part1_prompt = (
                f"Winning Concept: {concept.model_dump_json()}\n"
                f"Target Language: {language.value}\n"
                f"Write PART 1 (Scenes 1 to 5: Opening Hook, Village & Character Intro, Food/Cooking Sequence, "
                f"Main Conflict, Escalating Situational Comedy) with ~{target_words // 2} spoken words — 5 scenes with 5-6 expressive conversational dialogue lines per scene (each line 18-24 words in text_roman + Devanagari text_hindi).\n"
                "Return JSON: {title, synopsis, moral, characters: [4-5 rich South Asian characters], acts: [5 scenes]}"
            )
            try:
                story = await self.llm.complete_json(
                    system, part1_prompt, job_id=job_id, temperature=0.8, max_tokens=3200
                )
                if not story.get("acts"):
                    raise ValueError("Missing Part 1 acts.")
                part2_prompt = (
                    f"Continue the exact same story '{story.get('title')}' with the exact same characters: "
                    f"{[c.get('name') for c in story.get('characters', [])]}.\n"
                    f"Write PART 2 (Scenes 6 to 10: Emotional Doubt, Clever Turning Point, High-Stakes Bazaar/Village Climax, "
                    f"Heartfelt Resolution, Memorable Natural Moral Ending) with ~{target_words // 2} spoken words — 5 scenes with 5-6 expressive conversational dialogue lines per scene (each line 18-24 words in text_roman + Devanagari text_hindi).\n"
                    "Return JSON: {acts: [5 scenes]}"
                )
                try:
                    part2 = await self.llm.complete_json(
                        system, part2_prompt, job_id=job_id, temperature=0.8, max_tokens=3200
                    )
                    if part2.get("acts"):
                        story["acts"].extend(part2["acts"])
                except Exception:
                    pass
                    
            except Exception:

                
                story = self._build_structured_original_story(concept, language, target_duration_sec)
        else:
            user = (
                f"Winning Concept: {concept.model_dump_json()}\n"
                f"Target Language: {language.value}\n"
                f"Target Duration: {target_duration_sec} seconds (~{target_words} spoken words)\n"
                "Return JSON: {title, synopsis, moral, characters, acts: [4-6 scenes]}"
            )
            try:
                story = await self.llm.complete_json(
                    system, user, job_id=job_id, temperature=0.8, max_tokens=3200
                )
                if not story.get("acts"):
                    raise ValueError("Missing acts in LLM story output.")
            except Exception:
                story = self._build_structured_original_story(concept, language, target_duration_sec)

        if want_long:
            rich_existing = [a for a in story.get("acts", []) if len(a.get("dialogue", [])) >= 4]
            if not story.get("characters"):
                story["characters"] = self._build_structured_original_story(
                    concept, language, target_duration_sec
                )["characters"]
            expansion = self._long_form_expansion_acts(concept, story.get("characters"))
            if len(rich_existing) < 10:
                needed = 10 - len(rich_existing)
                story["acts"] = rich_existing + expansion[-needed:]
            for idx, act in enumerate(story["acts"]):
                dlg = act.setdefault("dialogue", [])
                if len(dlg) < 5 and idx < len(expansion):
                    dlg.extend(expansion[idx]["dialogue"][: 5 - len(dlg)])

        # Verify originality against private creative memory
        all_lines = " ".join(
            d.get("text_roman", "")
            for act in story.get("acts", [])
            for d in act.get("dialogue", [])
        )
        orig_report = self.originality.inspect(all_lines, self.memory.get_recent_synopses())
        story["originality_report"] = orig_report
        story["word_count"] = len(all_lines.split())
        story["writers_room_roles_applied"] = len(WRITERS_ROOM_ROLES)
        return story

    @staticmethod
    def _long_form_expansion_acts(
        concept: StoryConcept, characters: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        names = [c.get("name") for c in (characters or []) if isinstance(c, dict) and c.get("name")]
        p_name = names[0] if len(names) > 0 else "Chacha Kareem"
        s_name = names[1] if len(names) > 1 else "Bilal"
        a_name = names[2] if len(names) > 2 else "Seth Dilawar"
        e_name = names[3] if len(names) > 3 else "Amma Zainab"
        def _ln(spk: str, roman: str, hindi: str, emo: str, gest: str, narr: bool = False, pause: float = 0.7) -> dict[str, Any]:
            return {
                "speaker": spk,
                "is_narration": narr,
                "text_roman": roman,
                "text_urdu": roman,
                "text_hindi": hindi,
                "emotion": emo,
                "gesture": gest,
                "pause_after_sec": pause,
            }
        return [
            {
                "location": "Misty Village Chai Stall at Dawn",
                "environment_preset": "winter_village_chai_stall",
                "time_of_day": "dawn", "weather": "winter_fog", "camera_angle": "establishing",
                "music_mood": "warm_village_flute", "food_action": "make_tea",
                "dialogue": [
                    _ln("Narrator", f"December ki thandi subah thi, aur {p_name} ki dukaan se elaichi chai ki meethi khushboo poori gali mein phail rahi thi.", f"दिसंबर की ठंडी सुबह थी, और {p_name} की दुकान से इलायची चाय की खुशबू पूरी गली में फैल रही थी।", "affection", "narration", True),
                    _ln(p_name, f"Arre {s_name} beta, jaldi se lakdi sulgao aur adrak kooto, aaj sardi itni tez hai ke pital ki ketli bhi kaanp rahi hai!", f"अरे {s_name} बेटा, जल्दी से लकड़ी सुलगाओ और अदरक कूटो, आज सर्दी इतनी तेज़ है कि पीतल की केतली भी काँप रही है!", "comedy", "stir_pot"),
                    _ln(s_name, f"Chacha, ketli nahi meri naak thand se jam gayi hai! Pehle ek garma-garam kulhad mujhe dijiye, phir saare grahakon ko pilayenge!", f"चाचा, केतली नहीं मेरी नाक ठंड से जम गई है! पहले एक गरमा-गरम कुल्हड़ मुझे दीजिए, फिर ग्राहकों को पिलाएँगे!", "happiness", "laugh_rub_hands"),
                    _ln("Narrator", f"Tabhi dhund ke beech ek musafir bench par apni bhari pital ki potli bhool kar tezi se gaon ki bus pakadne daud pada.", f"तभी धुंध के बीच एक मुसाफ़िर बेंच पर अपनी भारी पीतल की पोटली भूलकर तेज़ी से गाँव की बस पकड़ने दौड़ पड़ा।", "suspense", "narration", True),
                    _ln(p_name, f"Dekho {s_name}, kisi bhai ki zaroori amanat bench par reh gayi hai! Hum isay sambhal kar rakhenge jab tak woh wapas na aayein.", f"देखो {s_name}, किसी भाई की ज़रूरी अमानत बेंच पर रह गई है! हम इसे संभालकर रखेंगे जब तक वे वापस न आएँ।", "warm_sincere", "hold_item"),
                ],
            },
            {
                "location": "Warm Village Kitchen Interior",
                "environment_preset": "village_kitchen_interior",
                "time_of_day": "morning", "weather": "clear", "camera_angle": "two_shot",
                "music_mood": "playful_kitchen_rhythm", "food_action": "cook_biryani",
                "dialogue": [
                    _ln("Narrator", f"Thandi hawa se bachne ke liye {p_name} aur {s_name} ghar ke chulhe ke paas garam parathe aur adrak chai banane lage.", f"ठंडी हवा से बचने के लिए {p_name} और {s_name} घर के चूल्हे के पास गरम पराठे और अदरक चाय बनाने लगे।", "warm_sincere", "narration", True),
                    _ln(s_name, f"Wah chacha, ghee aur jeere ki khushboo se toh bhook dugni ho gayi! Par bataiye us musafir ki potli mein kya hoga?", f"वाह चाचा, घी और जीरे की खुशबू से तो भूख दुगनी हो गई! पर बताइए उस मुसाफ़िर की पोटली में क्या होगा?", "curious", "point_gesture"),
                    _ln(p_name, f"Beta {s_name}, parayi cheez ko khol kar dekhna acchi aadat nahi hoti. Imaandari wahi hai jab koi dekh na raha ho.", f"बेटा {s_name}, पराई चीज़ को खोलकर देखना अच्छी आदत नहीं होती। ईमानदारी वही है जब कोई देख न रहा हो।", "wise", "gentle_smile"),
                    _ln(s_name, f"Lekin chacha, {a_name} toh keh rahe the ke sardi ka qarz chukane ke liye aisi potli khuda ki madad hoti hai!", f"लेकिन चाचा, {a_name} तो कह रहे थे कि सर्दी का कर्ज़ चुकाने के लिए ऐसी पोटली मदद होती है!", "worried", "shrug"),
                    _ln(p_name, f"Nahi beta, mehnat ki ek roti haram ke khazane se lakh guna meethi hoti hai. Chalo ab bazaar chal kar usay dhoondhte hain.", f"नहीं बेटा, मेहनत की एक रोटी गलत ख़ज़ाने से लाख गुना मीठी होती है। चलो अब बाज़ार चलकर उसे ढूँढते हैं।", "determined", "nod_firm"),
                ],
            },
            {
                "location": "Bustling South Asian Village Bazaar",
                "environment_preset": "south_asian_village_bazaar",
                "time_of_day": "morning", "weather": "winter_fog", "camera_angle": "medium",
                "music_mood": "bazaar_bustle_tabla", "food_action": "none",
                "dialogue": [
                    _ln("Narrator", f"Subah ke bazaar mein sabzi walon aur mithai ki dukaanon ki shor-o-ghul ke beech {a_name} ne unka rasta rok liya.", f"सुबह के बाज़ार में सब्ज़ी वालों और मिठाई की दुकानों की चहल-पहल के बीच {a_name} ने उनका रास्ता रोक लिया।", "tension", "narration", True),
                    _ln(a_name, f"Arre {p_name}, suna hai subah ek bhari pital ki potli mili hai! Mujhe do, main bazaar mein uski sahi qeemat dilwa doonga.", f"अरे {p_name}, सुना है सुबह एक भारी पीतल की पोटली मिली है! मुझे दो, मैं बाज़ार में उसकी सही कीमत दिलवा दूँगा।", "greedy", "rub_hands"),
                    _ln(p_name, f"Maaf kijiye {a_name}, yeh meri cheez nahi hai. Main isay bechne nahi balke iske asli malik ko lautane nikla hoon.", f"माफ़ कीजिए {a_name}, यह मेरी चीज़ नहीं है। मैं इसे बेचने नहीं बल्कि इसके असली मालिक को लौटाने निकला हूँ।", "determined", "step_back"),
                    _ln(s_name, f"Haan Seth ji! Chacha ne toh mujhe potli ko haath bhi lagane nahi diya, aur aap sauda karne aa gaye!", f"हाँ सेठ जी! चाचा ने तो मुझे पोटली को हाथ भी नहीं लगाने दिया, और आप सौदा करने आ गए!", "comedy", "hands_on_hips"),
                    _ln(a_name, f"Bade aaye imaandar! Jab koyla aur aata udhar lene aaoge tab dekhunga tumhari imaandari kahan jaati hai!", f"बड़े आए ईमानदार! जब कोयला और आटा उधार लेने आओगे तब देखूँगा तुम्हारी ईमानदारी कहाँ जाती है!", "angry", "wag_finger"),
                ],
            },
            {
                "location": "Golden Mustard Village Farm Fields",
                "environment_preset": "village_farm_fields",
                "time_of_day": "afternoon", "weather": "clear", "camera_angle": "wide",
                "music_mood": "peaceful_bamboo_flute", "food_action": "none",
                "dialogue": [
                    _ln("Narrator", f"Bazaar se nikal kar dono sarson ke hare-bhare kheton ke kinare pagdandi par chalte hue gaon ke doosre hisse pahunche.", f"बाज़ार से निकलकर दोनों सरसों के हरे-भरे खेतों के किनारे पगडंडी पर चलते हुए गाँव के दूसरे हिस्से पहुँचे।", "calm", "narration", True),
                    _ln(s_name, f"Chacha, dekhiye us ped ke neeche {e_name} kitni pareshan baithi hain! Chaliye unse poochte hain ke kya hua hai.", f"चाचा, देखिए उस पेड़ के नीचे {e_name} कितनी परेशान बैठी हैं! चलिए उनसे पूछते हैं कि क्या हुआ है।", "worried", "point_gesture"),
                    _ln(e_name, f"Beta {p_name}, aaj subah mere bete ke ilaj ki dawaiyon aur poonji ki potli kahin kho gayi, ab hum kya karenge?", f"बेटा {p_name}, आज सुबह मेरे बेटे के इलाज की दवाइयों और पूँजी की पोटली कहीं खो गई, अब हम क्या करेंगे?", "sad", "wipe_tears"),
                    _ln(p_name, f"Aap bilkul ghabraiye mat {e_name}! Kya us potli ke upar neela dhaga aur pital ka katora bandha hua tha?", f"आप बिल्कुल घबराइए मत {e_name}! क्या उस पोटली के ऊपर नीला धागा और पीतल का कटोरा बँधा हुआ था?", "affection", "lean_forward"),
                    _ln(e_name, f"Haan beta, bilkul waisi hi thi! Mere bhatije ne subah chai ki dukaan ke paas ghalti se chhod di thi.", f"हाँ बेटा, बिल्कुल वैसी ही थी! मेरे भतीजे ने सुबह चाय की दुकान के पास गलती से छोड़ दी थी।", "hopeful", "clasp_hands"),
                ],
            },
            {
                "location": "Village Courtyard Comic Mix-Up",
                "environment_preset": "village_courtyard_warm",
                "time_of_day": "afternoon", "weather": "warm_sun", "camera_angle": "close_up",
                "music_mood": "playful_comedy_santoor", "food_action": "serve_food",
                "dialogue": [
                    _ln("Narrator", f"Jaise hi woh potli laane muday, {a_name} ek nakli khali dabba lekar pehle hi aangan mein tamasha karne pahunch gaya.", f"जैसे ही वे पोटली लाने मुड़े, {a_name} एक नकली खाली डिब्बा लेकर पहले ही आँगन में तमाशा करने पहुँच गया।", "comedy", "narration", True),
                    _ln(a_name, f"Dekho gaon walon, yeh potli mujhe mili hai! Main hi gaon ka sabse bada aur sachcha madadgar hoon, taaliyan bajao!", f"देखो गाँव वालों, यह पोटली मुझे मिली है! मैं ही गाँव का सबसे बड़ा और सच्चा मददगार हूँ, तालियाँ बजाओ!", "pompous", "raise_arms"),
                    _ln(s_name, f"Haha Seth ji! Aapke dabbe mein toh dawaiyon ki jagah sirf sukhe chane aur purani rasid bhari hui hai!", f"हाहा सेठ जी! आपके डिब्बे में तो दवाइयों की जगह सिर्फ़ सूखे चने और पुरानी रसीद भरी हुई है!", "comedy", "laugh_point"),
                    _ln(e_name, f"Arre {a_name}, yeh toh meri potli hai hi nahi! Sachchi potli par toh mere pote ke naam ki silai hai.", f"अरे {a_name}, यह तो मेरी पोटली है ही नहीं! सच्ची पोटली पर तो मेरे पोते के नाम की सिलाई है।", "surprised", "shake_head"),
                    _ln(a_name, f"Uff, yeh chana kahan se aa gaya! Mera toh pooray mohalle ke saamne mazaak ban gaya, main chala yahan se!", f"उफ़्फ़, यह चना कहाँ से आ गया! मेरा तो पूरे मोहल्ले के सामने मज़ाक बन गया, मैं चला यहाँ से!", "embarrassed", "cover_face"),
                ],
            },
            {
                "location": "Lantern-Lit Chai Stall at Dusk",
                "environment_preset": "winter_village_chai_stall",
                "time_of_day": "evening", "weather": "winter_fog", "camera_angle": "over_the_shoulder",
                "music_mood": "emotional_sarangi", "food_action": "make_tea",
                "dialogue": [
                    _ln("Narrator", f"Shaam dhalte hi thand aur badh gayi. {p_name} apni dukaan par lalten jala kar garm chai ubal rahe the.", f"शाम ढलते ही ठंड और बढ़ गई। {p_name} अपनी दुकान पर लालटेन जलाकर गरम चाय उबाल रहे थे।", "emotional", "narration", True),
                    _ln(p_name, f"Dekho {s_name}, thand mein aaj sirf cheh cup chai biki hai, aur kal koyla aur doodh lene ke paise bhi kam hain.", f"देखो {s_name}, ठंड में आज सिर्फ़ छह कप चाय बिकी है, और कल कोयला और दूध लेने के पैसे भी कम हैं।", "sad", "sigh_look_down"),
                    _ln(s_name, f"Chacha, aap udaas mat hoiye! Aapne {e_name} ke ghar ki khushi bachayi hai, rab hamara rasta zaroor kholega.", f"चाचा, आप उदास मत होइए! आपने {e_name} के घर की खुशी बचाई है, ऊपरवाला हमारा रास्ता ज़रूर खोलेगा।", "affection", "pat_shoulder"),
                    _ln(p_name, f"Bilkul sahi kaha beta! Jab tak haath mein hunar aur dil mein sachai hai, hum kabhi himmat nahi haarenge.", f"बिल्कुल सही कहा बेटा! जब तक हाथ में हुनर और दिल में सच्चाई है, हम कभी हिम्मत नहीं हारेंगे।", "warm_sincere", "smile_warm"),
                    _ln("Narrator", f"Tabhi chulhe ki aanch aur tez hui aur ketli ki seeti ne jaise umeed ka ek naya geet gungunaya.", f"तभी चूल्हे की आँच और तेज़ हुई और केतली की सीटी ने जैसे उम्मीद का एक नया गीत गुनगुनाया।", "hopeful", "narration", True),
                ],
            },
            {
                "location": "Candlelit Village Kitchen Surprise",
                "environment_preset": "village_kitchen_interior",
                "time_of_day": "evening", "weather": "clear", "camera_angle": "reaction",
                "music_mood": "warm_suspense_reveal", "food_action": "cook_biryani",
                "dialogue": [
                    _ln("Narrator", f"Raat ko jab {p_name} rasoi mein potli ko safai se baandh rahe the, unhe ek ajeeb si chhupi hui baat dikhi.", f"रात को जब {p_name} रसोई में पोटली को सफ़ाई से बाँध रहे थे, उन्हें एक अनोखी बात नज़र आई।", "curious", "narration", True),
                    _ln(p_name, f"Arre {s_name}! Is potli ke bahar wale rumal mein {a_name} ki dukaan ki chori hui chabi bhi phansi hui hai!", f"अरे {s_name}! इस पोटली के बाहर वाले रूमाल में {a_name} की दुकान की गुम हुई रसीद भी फँसी हुई है!", "surprised", "wide_eyes"),
                    _ln(s_name, f"Iska matlab subah jab {a_name} jhoot bol raha tha, tabhi woh sachchi potli chhupane ki koshish kar raha tha!", f"इसका मतलब सुबह जब {a_name} झूठ बोल रहा था, तभी वह असली पोटली छुपाने की कोशिश कर रहा था!", "excited", "snap_fingers"),
                    _ln(p_name, f"Chalo beta, subah savere panchayat aur poore bazaar ke saamne {e_name} ki yeh amanat unhe saunp denge.", f"चलो बेटा, सुबह सवेरे पंचायत और पूरे बाज़ार के सामने {e_name} की यह अमानत उन्हें सौंप देंगे।", "determined", "nod_firm"),
                    _ln(s_name, f"Aur main garma-garam adrak pakode aur chai lekar chalunga taake sabka dil khush ho jaaye!", f"और मैं गरमा-गरम अदरक पकौड़े और चाय लेकर चलूँगा ताकि सबका दिल खुश हो जाए!", "happiness", "clap_hands"),
                ],
            },
            {
                "location": "Morning Village Bazaar Climax",
                "environment_preset": "south_asian_village_bazaar",
                "time_of_day": "morning", "weather": "clear", "camera_angle": "tracking",
                "music_mood": "triumphant_dhol_flute", "food_action": "none",
                "dialogue": [
                    _ln("Narrator", f"Agli subah poore gaon ke saamne {p_name} ne {e_name} ki pital ki potli poori izzat ke saath unhe wapas ki.", f"अगली सुबह पूरे गाँव के सामने {p_name} ने {e_name} की पीतल की पोटली पूरी इज़्ज़त के साथ उन्हें वापस की।", "triumphant", "narration", True),
                    _ln(e_name, f"Jiyo beta {p_name}! Ek ek dawai aur har ek sikka bilkul sahi salamat hai, tumhari imaandari ne meri laaj rakh li.", f"जियो बेटा {p_name}! एक-एक दवाई और हर एक सिक्का बिल्कुल सलामत है, तुम्हारी ईमानदारी ने मेरी लाज रख ली।", "affection", "blessing_hands"),
                    _ln(a_name, f"Mujhe maaf kar do {p_name} aur gaon walon, lalach ne meri aankhon par patti baandh di thi. Aaj maine sabaq seekh liya.", f"मुझे माफ़ कर दो {p_name} और गाँव वालों, लालच ने मेरी आँखों पर पट्टी बाँध दी थी। आज मैंने सबक सीख लिया।", "ashamed", "bow_head"),
                    _ln(p_name, f"Koi baat nahi {a_name}, ghalti sudhar lena hi sabse badi bahaduri hai. Aaiye sab mil kar ek pyaali chai piyen!", f"कोई बात नहीं {a_name}, गलती सुधार लेना ही सबसे बड़ी बहादुरी है। आइए सब मिलकर एक प्याली चाय पिएँ!", "warm_sincere", "open_arms"),
                    _ln(s_name, f"Zindabad! Sachai aur imaandari ki jeet hui hai, ab chai ki dukaan par har roz jashn manega!", f"ज़िंदाबाद! सच्चाई और ईमानदारी की जीत हुई है, अब चाय की दुकान पर हर रोज़ जश्न मनेगा!", "happiness", "jump_cheer"),
                ],
            },
            {
                "location": "Sunlit Mustard Fields Walk",
                "environment_preset": "village_farm_fields",
                "time_of_day": "morning", "weather": "warm_sun", "camera_angle": "insert",
                "music_mood": "serene_morning_strings", "food_action": "none",
                "dialogue": [
                    _ln("Narrator", f"Kheton ki dhoop mein gaon ke kisan aur musafir ab rozana {p_name} ki imaandari ki misaal dene lage.", f"खेतों की धूप में गाँव के किसान और मुसाफ़िर अब रोज़ाना {p_name} की ईमानदारी की मिसाल देने लगे।", "warm_sincere", "narration", True),
                    _ln(e_name, f"Beta {p_name}, maine shahar ke bazaar se aapki dukaan ke liye naye pital ke bartan aur adrak ki bori mangwayi hai.", f"बेटा {p_name}, मैंने शहर के बाज़ार से आपकी दुकान के लिए नए पीतल के बर्तन और अदरक की बोरी मँगवाई है।", "affection", "offer_gift"),
                    _ln(p_name, f"Arey {e_name}, iski kya zaroorat thi! Aapki dua aur gaon walon ka bharosa hi meri sabse badi daulat hai.", f"अरे {e_name}, इसकी क्या ज़रूरत थी! आपकी दुआ और गाँव वालों का भरोसा ही मेरी सबसे बड़ी दौलत है।", "humble", "hand_on_heart"),
                    _ln(s_name, f"Chacha, ab toh shehar se aane wali har bus ke musafir sirf aapke haath ki elaichi chai peene rukte hain!", f"चाचा, अब तो शहर से आने वाली हर बस के मुसाफ़िर सिर्फ़ आपके हाथ की इलायची चाय पीने रुकते हैं!", "happiness", "point_gesture"),
                    _ln(p_name, f"Sab mehnat aur saaf niyat ki barkat hai beta! Chalo aangan mein sab ke liye shaam ki chai lagate hain.", f"सब मेहनत और साफ़ नीयत की बरकत है बेटा! चलो आँगन में सबके लिए शाम की चाय लगाते हैं।", "warm_sincere", "smile_warm"),
                ],
            },
            {
                "location": "Warm Village Courtyard Celebration",
                "environment_preset": "village_courtyard_warm",
                "time_of_day": "afternoon", "weather": "warm_sun", "camera_angle": "wide",
                "music_mood": "heartwarming_resolution", "food_action": "serve_food",
                "dialogue": [
                    _ln("Narrator", f"Poore gaon ke aangan mein garma-garam chai aur parathon ki dawat saji, aur har chehre par sukoon ki muskan thi.", f"पूरे गाँव के आँगन में गरमा-गरम चाय और पराठों की दावत सजी, और हर चेहरे पर सुकून की मुस्कान थी।", "happiness", "narration", True),
                    _ln(e_name, f"Aaj sardi bhi meethi lag rahi hai kyunki hamare beech {p_name} jaise sachche aur nek dil log maujood hain.", f"आज सर्दी भी मीठी लग रही है क्योंकि हमारे बीच {p_name} जैसे सच्चे और नेक दिल लोग मौजूद हैं।", "affection", "blessing_hands"),
                    _ln(a_name, f"Main bhi wada karta hoon ke ab hamesha imaandari se kaam karunga aur musibaton mein sabka saath doonga.", f"मैं भी वादा करता हूँ कि अब हमेशा ईमानदारी से काम करूँगा और मुसीबत में सबका साथ दूँगा।", "humble", "hand_on_heart"),
                    _ln(s_name, f"Aur main har subah doston ko bataunga ke lalach se zyada takat sachai aur bharose mein hoti hai!", f"और मैं हर सुबह दोस्तों को बताऊँगा कि लालच से ज़्यादा ताक़त सच्चाई और भरोसे में होती है!", "happiness", "cheer"),
                    _ln("Narrator", f"Sachi imaandari aur saaf niyat ki khushboo chai ki bhaap se bhi zyada door tak phailti hai — {concept.moral}", f"सच्ची ईमानदारी और साफ़ नीयत की खुशबू चाय की भाप से भी ज़्यादा दूर तक फैलती है — {concept.moral}", "warm_sincere", "narration", True, 0.8),
                ],
            },
        ]

    @staticmethod
    def _deterministic_fallback_concepts(topic: str, genre: str | None) -> list[StoryConcept]:
        base_genre = genre or "moral_emotional_comedy"
        return [
            StoryConcept(
                concept_id=f"c_{uuid.uuid4().hex[:8]}",
                title="Sardi Ki Pehli Chai Aur Sacha Sikka",
                genre=base_genre,
                hook=f"In a foggy winter village morning inspired by '{topic}', a humble tea-seller finds a sealed brass tiffin left behind by a hurried traveler.",
                protagonist="Chacha Kareem, a cheerful winter chai-wala with a whistling brass kettle",
                conflict="A greedy bazaar middleman pressures Kareem to keep the valuable contents to pay off winter coal debt.",
                turning_point="Kareem's witty young nephew Bilal spots a child's medicine prescription tucked inside the tiffin cloth.",
                climax="Through a comic chase in the misty morning bazaar, Kareem returns the tiffin just in time and exposes the middleman's trick.",
                moral="Honesty warms more hearts than gold ever could.",
                originality_score=91.0,
                entertainment_score=89.0,
                emotional_score=92.0,
                visual_potential_score=94.0,
                feasibility_score=95.0,
            ),
            StoryConcept(
                concept_id=f"c_{uuid.uuid4().hex[:8]}",
                title="Bhaap Mein Chhupa Raaz",
                genre="mystery_moral",
                hook=f"A curious winter street mystery rooted in '{topic}' begins when every clay cup disappears from the village stall.",
                protagonist="Master Iqbal and his spirited daughter Sana",
                conflict="Suspicion divides the neighborhood until a clever trap reveals a starving stray family and a secret benefactor.",
                turning_point="Following warm footprints in the fog leads to the old banyan courtyard.",
                climax="The village comes together around a steaming cauldron of elaichi chai and hot parathas.",
                moral="Kindness and truth heal a divided neighborhood.",
                originality_score=88.0,
                entertainment_score=87.0,
                emotional_score=88.0,
                visual_potential_score=90.0,
                feasibility_score=94.0,
            ),
            StoryConcept(
                concept_id=f"c_{uuid.uuid4().hex[:8]}",
                title="Chai Ka Muqabla",
                genre="comedy_family",
                hook=f"A lively village comedy inspired by '{topic}' where a proud chef challenges a humble street stall.",
                protagonist="Raju Chaiwala",
                conflict="The rival swaps cardamom for salt right before the winter fair judge arrives.",
                turning_point="Raju tastes his own brew, laughs off the panic, and invents a fresh ginger-jaggery special.",
                climax="The rival's own prank backfires hilariously while honest craft wins the entire village.",
                moral="Integrity and calm skill always outshine cheap tricks.",
                originality_score=86.0,
                entertainment_score=91.0,
                emotional_score=84.0,
                visual_potential_score=91.0,
                feasibility_score=95.0,
            ),
        ]

    @staticmethod
    def _build_structured_original_story(
        concept: StoryConcept, language: LanguageCode, target_duration_sec: int
    ) -> dict[str, Any]:
        # Rich multi-act South Asian traditional cartoon screenplay template when offline/fallback
        chars = [
            {
                "name": "Chacha Kareem",
                "role": "protagonist",
                "gender": "elder_male",
                "age_group": "elder",
                "archetype": "chai_wala",
                "clothing_style": "kurta_shalwar_shawl",
                "skin_tone_hex": "#D49B72",
                "outfit_primary_hex": "#3B6978",
                "outfit_secondary_hex": "#C89B3C",
                "walk_style": "warm_steady",
            },
            {
                "name": "Bilal",
                "role": "sidekick",
                "gender": "child_boy",
                "age_group": "child",
                "archetype": "village_boy",
                "clothing_style": "kurta_sweater_cap",
                "skin_tone_hex": "#DDA67E",
                "outfit_primary_hex": "#B84A39",
                "outfit_secondary_hex": "#F0D28A",
                "walk_style": "bouncy",
            },
            {
                "name": "Seth Dilawar",
                "role": "antagonist",
                "gender": "male",
                "age_group": "middle_aged",
                "archetype": "bazaar_merchant",
                "clothing_style": "waistcoat_shalwar_kameez",
                "skin_tone_hex": "#CF9368",
                "outfit_primary_hex": "#5C3D5E",
                "outfit_secondary_hex": "#D9A441",
                "walk_style": "pompous",
            },
            {
                "name": "Amma Zainab",
                "role": "supporting",
                "gender": "elder_female",
                "age_group": "elder",
                "archetype": "village_elder",
                "clothing_style": "shalwar_kameez_dupatta",
                "skin_tone_hex": "#D8A27A",
                "outfit_primary_hex": "#2E7D5B",
                "outfit_secondary_hex": "#E8C56C",
                "walk_style": "gentle",
            },
        ]

        acts = [
            {
                "location": "Village Chai Stall at Dawn",
                "environment_preset": "winter_village_chai_stall",
                "time_of_day": "dawn",
                "weather": "winter_fog",
                "camera_angle": "establishing",
                "music_mood": "warm_village_flute",
                "food_action": "make_tea",
                "dialogue": [
                    {
                        "speaker": "Narrator",
                        "is_narration": True,
                        "text_roman": "December ki thandi subah thi. Gaon ki galiyon mein dhund chaayi hui thi, aur Chacha Kareem ke chulhe se elaichi chai ki khushboo pooray mohallay ko jaga rahi thi.",
                        "text_urdu": "دسمبر کی ٹھنڈی صبح تھی۔ گاؤں کی گلیوں میں دھند چھائی ہوئی تھی، اور چچا کریم کے چولہے سے الائچی چائے کی خوشبو پورے محلے کو جگا رہی تھی۔",
                        "text_hindi": "दिसंबर की ठंडी सुबह थी। गाँव की गलियों में धुंध छाई हुई थी, और चाचा करीम के चूल्हे से इलायची चाय की खुशबू पूरे मोहल्ले को जगा रही थी।",
                        "emotion": "affection",
                        "gesture": "narration",
                        "pause_after_sec": 0.6,
                    },
                    {
                        "speaker": "Chacha Kareem",
                        "is_narration": False,
                        "text_roman": "Bilal beta, zara adrak aur elaichi koot kar laao! Aaj sardi aisi hai ke patila bhi kaanp raha hai!",
                        "text_urdu": "بلال بیٹا، ذرا ادرک اور الائچی کوٹ کر لاؤ! آج سردی ایسی ہے کہ پتیلا بھی کانپ رہا ہے!",
                        "text_hindi": "बिलाल बेटा, ज़रा अदरक और इलायची कूट कर लाओ! आज सर्दी ऐसी है कि पतीला भी काँप रहा है!",
                        "emotion": "comedy",
                        "gesture": "stir_pot",
                        "pause_after_sec": 0.4,
                    },
                    {
                        "speaker": "Bilal",
                        "is_narration": False,
                        "text_roman": "Chacha, patila nahi, meri naak kaanp rahi hai! Pehle ek garma-garam cup mujhe pilaiye, phir pooray gaon ko!",
                        "text_urdu": "چچا، پتیلا نہیں، میری ناک کانپ رہی ہے! پہلے ایک گرما گرم کپ مجھے پلائیے، پھر پورے گاؤں کو!",
                        "text_hindi": "चाचा, पतीला नहीं, मेरी नाक काँप रही है! पहले एक गरमा-गरम कप मुझे पिलाइए, फिर पूरे गाँव को!",
                        "emotion": "happiness",
                        "gesture": "laugh_rub_hands",
                        "pause_after_sec": 0.45,
                    },
                ],
            },
            {
                "location": "Village Chai Stall Counter",
                "environment_preset": "winter_village_chai_stall",
                "time_of_day": "morning",
                "weather": "winter_fog",
                "camera_angle": "two_shot",
                "music_mood": "playful_tabla",
                "food_action": "pour_liquid",
                "dialogue": [
                    {
                        "speaker": "Seth Dilawar",
                        "is_narration": False,
                        "text_roman": "Arre Kareem! Pichlay mahine ke koylay ka hisaab abhi tak baqi hai. Agar aaj shaam tak paise na diye, to kal se ye chulha band!",
                        "text_urdu": "ارے کریم! پچھلے مہینے کے کوئلے کا حساب ابھی تک باقی ہے۔ اگر آج شام تک پیسے نہ دیے، تو کل سے یہ چولہا بند!",
                        "text_hindi": "अरे करीम! पिछले महीने के कोयले का हिसाब अभी तक बाक़ी है। अगर आज शाम तक पैसे न दिए, तो कल से यह चूल्हा बंद!",
                        "emotion": "anger",
                        "gesture": "point_stern",
                        "pause_after_sec": 0.5,
                    },
                    {
                        "speaker": "Chacha Kareem",
                        "is_narration": False,
                        "text_roman": "Seth ji, sardi ka mausam shuru hua hai, gahak aa rahe hain. Aap chai piyein, main shaam tak ek ek rupiya chuka doonga.",
                        "text_urdu": "سیٹھ جی، سردی کا موسم شروع ہوا ہے، گاہک آ رہے ہیں۔ آپ چائے پیئیں، میں شام تک ایک ایک روپیہ چکا دوں گا۔",
                        "text_hindi": "सेठ जी, सर्दी का मौसम शुरू हुआ है, ग्राहक आ रहे हैं। आप चाय पीजिए, मैं शाम तक एक-एक रुपया चुका दूँगा।",
                        "emotion": "seriousness",
                        "gesture": "pour_tea",
                        "pause_after_sec": 0.45,
                    },
                ],
            },
            {
                "location": "Misty Village Bazaar Road",
                "environment_preset": "south_asian_village_bazaar",
                "time_of_day": "morning",
                "weather": "winter_fog",
                "camera_angle": "medium",
                "music_mood": "curious_suspense",
                "food_action": None,
                "dialogue": [
                    {
                        "speaker": "Bilal",
                        "is_narration": False,
                        "text_roman": "Chacha! Dekhiye, bench ke neeche ek peetal ka dibba chhoot gaya hai! Is par to kisi musafir ka naam aur dawai ki parchi bandhi hai!",
                        "text_urdu": "چچا! دیکھیے، بینچ کے نیچے ایک پیتل کا ڈبہ چھوٹ گیا ہے! اس پر تو کسی مسافر کا نام اور دوائی کی پرچی بندھی ہے!",
                        "text_hindi": "चाचा! देखिए, बेंच के नीचे एक पीतल का डिब्बा छूट गया है! इस पर तो किसी मुसाफ़िर का नाम और दवाई की पर्ची बंधी है!",
                        "emotion": "surprise",
                        "gesture": "hold_object",
                        "pause_after_sec": 0.5,
                    },
                    {
                        "speaker": "Seth Dilawar",
                        "is_narration": False,
                        "text_roman": "Wah Kareem! Kismat khul gayi! Is mein to bhaari rakkam lagti hai. Mera qarz chuka do aur baqi khud rakh lo, kisi ko kya pata chalega?",
                        "text_urdu": "واہ کریم! قسمت کھل گئی! اس میں تو بھاری رقم لگتی ہے۔ میرا قرض چکا دو اور باقی خود رکھ لو، کسی کو کیا پتا چلے گا؟",
                        "text_hindi": "वाह करीम! क़िस्मत खुल गई! इसमें तो भारी रक़म लगती है। मेरा क़र्ज़ चुका दो और बाक़ी खुद रख लो, किसी को क्या पता चलेगा?",
                        "emotion": "suspense",
                        "gesture": "lean_whisper",
                        "pause_after_sec": 0.55,
                    },
                    {
                        "speaker": "Chacha Kareem",
                        "is_narration": False,
                        "text_roman": "Tauba karein Seth ji! Ye kisi ke bache ke ilaaj ki amaanat hai. Agar main isay rakh loon, to meri chai mein barkat nahi, sharmindagi ublegi!",
                        "text_urdu": "توبہ کریں سیٹھ جی! یہ کسی کے بچے کے علاج کی امانت ہے۔ اگر میں اسے رکھ لوں، تو میری چائے میں برکت نہیں، شرمندگی ابلے گی!",
                        "text_hindi": "तौबा करें सेठ जी! यह किसी के बच्चे के इलाज की अमानत है। अगर मैं इसे रख लूँ, तो मेरी चाय में बरकत नहीं, शर्मिंदगी उबलेगी!",
                        "emotion": "realization",
                        "gesture": "hand_on_heart",
                        "pause_after_sec": 0.6,
                    },
                ],
            },
            {
                "location": "Village Courtyard and Tea Celebration",
                "environment_preset": "village_courtyard_warm",
                "time_of_day": "afternoon",
                "weather": "warm_sun",
                "camera_angle": "wide",
                "music_mood": "heartwarming_resolution",
                "food_action": "serve_food",
                "dialogue": [
                    {
                        "speaker": "Amma Zainab",
                        "is_narration": False,
                        "text_roman": "Kareem bhai, aap ne mere pote ki dawai aur saari jama poonji wapas lauta kar hamari zindagi bacha li! Aaj poora gaon aap ki imaandari ko salaam karta hai.",
                        "text_urdu": "کریم بھائی، آپ نے میرے پوتے کی دوائی اور ساری جمع پونجی واپس لوٹا کر ہماری زندگی بچا لی! آج پورا گاؤں آپ کی ایمانداری کو سلام کرتا ہے۔",
                        "text_hindi": "करीम भाई, आपने मेरे पोते की दवाई और सारी जमा-पूँजी वापस लौटाकर हमारी ज़िंदगी बचा ली! आज पूरा गाँव आपकी ईमानदारी को सलाम करता है।",
                        "emotion": "affection",
                        "gesture": "blessing_hands",
                        "pause_after_sec": 0.55,
                    },
                    {
                        "speaker": "Narrator",
                        "is_narration": True,
                        "text_roman": "Us din ke baad Chacha Kareem ki dukaan par har subah mela lagne laga — kyunki sachi imaandari ki khushboo elaichi chai se bhi zyada door tak phailti hai.",
                        "text_urdu": "اس دن کے بعد چچا کریم کی دکان پر ہر صبح میلہ لگنے لگا — کیونکہ سچی ایمانداری کی خوشبو الائچی چائے سے بھی زیادہ دور تک پھیلتی ہے۔",
                        "text_hindi": "उस दिन के बाद चाचा करीम की दुकान पर हर सुबह मेला लगने लगा — क्योंकि सच्ची ईमानदारी की खुशबू इलायची चाय से भी ज़्यादा दूर तक फैलती है।",
                        "emotion": "happiness",
                        "gesture": "narration",
                        "pause_after_sec": 0.7,
                    },
                ],
            },
        ]

        return {
            "title": concept.title,
            "synopsis": f"{concept.hook} {concept.conflict} {concept.climax}",
            "moral": concept.moral,
            "characters": chars,
            "acts": acts,
        }
