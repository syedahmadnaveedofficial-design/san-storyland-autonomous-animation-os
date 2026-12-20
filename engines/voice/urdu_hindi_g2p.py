from __future__ import annotations

import re


class UrduHindiG2PProcessor:
    """
    Speech Science & Grapheme-to-Phoneme (G2P) Normalizer for Urdu, Roman Urdu,
    and Hindi Hindustani (Part 18 & DEF-03).

    Verified finding: Kokoro-82M (`lang_code='h'`, Apache-2.0) routes through
    espeak-ng `hi` G2P, which requires Devanagari script for accurate Hindustani
    phonology. Raw Perso-Arabic Nastaliq or English-spelled Roman Urdu degrades
    if passed directly. This processor deterministically converts Urdu Nastaliq
    and Roman Urdu/Hindustani into phonetic Devanagari (preserving nuqta Urdu
    phonemes क़ ख़ ग़ ज़ फ़) and expands numerals & prosodic punctuation.
    """

    NUMBERS_HI: dict[str, str] = {
        "0": "शून्य", "1": "एक", "2": "दो", "3": "तीन", "4": "चार", "5": "पाँच",
        "6": "छह", "7": "सात", "8": "आठ", "9": "नौ", "10": "दस",
        "11": "ग्यारह", "12": "बारह", "15": "पंद्रह", "20": "बीस", "25": "पच्चीस",
        "30": "तीस", "40": "चालीस", "50": "पचास", "60": "साठ", "100": "सौ", "1000": "हज़ार",
    }

    URDU_CHAR_MAP: dict[str, str] = {
        "آ": "आ", "ا": "अ", "ب": "ब", "پ": "प", "ت": "त", "ٹ": "ट", "ث": "स",
        "ج": "ज", "چ": "च", "ح": "ह", "خ": "ख़", "د": "द", "ڈ": "ड", "ذ": "ज़",
        "ر": "र", "ڑ": "ड़", "ز": "ज़", "ژ": "झ़", "س": "स", "ش": "श", "ص": "स",
        "ض": "ज़", "ط": "त", "ظ": "ज़", "ع": "अ", "غ": "ग़", "ف": "फ़", "ق": "क़",
        "ک": "क", "گ": "ग", "ل": "ल", "م": "म", "ن": "न", "ں": "ँ", "و": "व",
        "ہ": "ह", "ھ": "ह", "ء": "", "ی": "ई", "ے": "ए", "۔": "।", "،": ",", "؟": "?",
    }

    ROMAN_WORD_DICT: dict[str, str] = {
        "suraj": "सूरज", "ki": "की", "ka": "का", "ke": "के", "ko": "को", "se": "से", "mein": "में",
        "par": "पर", "aur": "और", "ya": "या", "to": "तो", "hi": "ही", "bhi": "भी", "nahi": "नहीं",
        "na": "न", "hai": "है", "hain": "हैं", "tha": "था", "thi": "थी", "thay": "थे", "theen": "थीं",
        "ho": "हो", "hoga": "होगा", "hogi": "होगी", "raha": "रहा", "rahi": "रही", "rahe": "रहे",
        "gaya": "गया", "gayi": "गई", "gaye": "गए", "kar": "कर", "karna": "करना", "karta": "करता",
        "karte": "करते", "karti": "करती", "diya": "दिया", "liya": "लिया", "mila": "मिला", "mili": "मिली",
        "ek": "एक", "do": "दो", "sab": "सब", "har": "हर", "yeh": "यह", "woh": "वह", "is": "इस",
        "us": "उस", "hum": "हम", "tum": "तुम", "aap": "आप", "main": "मैं", "maine": "मैंने",
        "mera": "मेरा", "meri": "मेरी", "mere": "मेरे", "hamara": "हमारा", "hamari": "हमारी",
        "hamare": "हमारे", "tumhara": "तुम्हारा", "tumhari": "तुम्हारी", "apna": "अपना", "apni": "अपनी",
        "apne": "अपने", "gaon": "गाँव", "shehar": "शहर", "ghar": "घर", "bazaar": "बाज़ार",
        "dukaan": "दुकान", "karkhanay": "कारखाने", "school": "स्कूल", "haveli": "हवेली",
        "sehan": "सहन", "aangan": "आँगन", "baramday": "बरामदे", "darya": "दरिया", "ghat": "घाट",
        "subah": "सुबह", "dopahar": "दोपहर", "shaam": "शाम", "sham": "शाम", "raat": "रात",
        "sardi": "सर्दी", "barsaat": "बरसात", "dhoop": "धूप", "dhund": "धुंध", "andhera": "अंधेरा",
        "roshni": "रोशनी", "laltain": "लालटेन", "chai": "चाय", "elaichi": "इलायची", "doodh": "दूध",
        "patti": "पत्ती", "kulhad": "कुल्हड़", "ketli": "केतली", "chulhe": "चूल्हे", "rasoi": "रसोई",
        "jalebi": "जलेबी", "jalebiyan": "जलेबियाँ", "halwai": "हलवाई", "meethi": "मीठी",
        "khushboo": "ख़ुशबू", "mehak": "महक", "garam": "गरम", "garma": "गरमा", "thandi": "ठंडी",
        "bhaap": "भाप", "lakri": "लकड़ी", "sheesham": "शीशम", "shahteer": "शहतीर", "randa": "रंदा",
        "aari": "आरी", "darwaza": "दरवाज़ा", "khirki": "खिड़की", "chhat": "छत", "sandookcha": "संदूक़चा",
        "peetal": "पीतल", "sona": "सोना", "ashrafiyan": "अशरफ़ियाँ", "mohar": "मोहर", "kagaz": "काग़ज़",
        "amaanat": "अमानत", "waqf": "वक़्फ़", "imaandari": "ईमानदारी", "imaandar": "ईमानदार",
        "sach": "सच", "sachai": "सच्चाई", "sachchi": "सच्ची", "jhoot": "झूठ", "lalach": "लालच",
        "dhoka": "धोखा", "insaaf": "इंसाफ़", "mehnat": "मेहनत", "mehnati": "मेहनती", "hunar": "हुनर",
        "barkat": "बरकत", "bhalai": "भलाई", "sharmindagi": "शर्मिंदगी", "bahaduri": "बहादुरी",
        "maaf": "माफ़", "khushi": "ख़ुशी", "udas": "उदास", "gusse": "ग़ुस्से", "ghabrao": "घबराओ",
        "ustad": "उस्ताद", "ibrahim": "इब्राहीम", "noor": "नूर", "malik": "मलिक", "zafar": "ज़फ़र",
        "bibi": "बीबी", "ruqayya": "रुक़य्या", "masterji": "मास्टरजी", "salman": "सलमान",
        "chacha": "चाचा", "kareem": "करीम", "bilal": "बिलाल", "seth": "सेठ", "dilawar": "दिलावर",
        "amma": "अम्मा", "zainab": "ज़ैनब", "hakeem": "हकीम", "rasheed": "रशीद",
        "abba": "अब्बा", "jaan": "जान", "beta": "बेटा", "beti": "बेटी", "bachi": "बच्ची",
        "bachon": "बच्चों", "bhai": "भाई", "behan": "बहन", "sahab": "साहब", "ji": "जी",
        "buzurgon": "बुज़ुर्गों", "panchayat": "पंचायत", "karigar": "कारीगर", "thekedar": "ठेकेदार",
        "munshi": "मुंशी", "dost": "दोस्त", "purani": "पुरानी", "purana": "पुराना", "nayi": "नई",
        "naya": "नया", "mazboot": "मज़बूत", "kachi": "कच्ची", "khokhli": "खोखली", "asli": "असली",
        "khufia": "ख़ुफ़िया", "tala": "ताला", "chabi": "चाबी", "pech": "पेंच", "jorh": "जोड़",
        "phool": "फूल", "kanwal": "कमल", "angothi": "अँगूठी", "kitabein": "किताबें", "kitab": "किताब",
        "ilm": "इल्म", "sabaq": "सबक़", "zindagi": "ज़िंदगी", "duniya": "दुनिया", "waqt": "वक़्त",
        "din": "दिन", "dinon": "दिनों", "aaj": "आज", "kal": "कल", "ab": "अब", "abhi": "अभी",
        "kabhi": "कभी", "pehle": "पहले", "baad": "बाद", "saath": "साथ", "saamne": "सामने",
        "andar": "अंदर", "bahar": "बाहर", "upar": "ऊपर", "neeche": "नीचे", "yahan": "यहाँ",
        "wahan": "वहाँ", "kahan": "कहाँ", "kaise": "कैसे", "kya": "क्या", "kaun": "कौन",
        "kyunki": "क्योंकि", "agar": "अगर", "magar": "मगर", "lekin": "लेकिन", "phir": "फिर",
        "dekhiye": "देखिए", "suno": "सुनो", "ruko": "रुको", "chalo": "चलो", "chaliye": "चलिए",
        "aaiye": "आइए", "lijiye": "लीजिए", "batao": "बताओ", "yaad": "याद", "rakhna": "रखना",
        "shabash": "शाबाश", "wah": "वाह", "arre": "अरे", "bilkul": "बिल्कुल", "zaroori": "ज़रूरी",
        "befikar": "बेफ़िक्र", "hargiz": "हरगिज़", "inshaallah": "इंशाअल्लाह", "subhanallah": "सुभानअल्लाह",
        "assalam": "अस्सलाम", "alaikum": "अलैकुम", "salaam": "सलाम",
    }

    ROMAN_DIGRAPHS: list[tuple[str, str]] = [
        ("sh", "श"), ("ch", "च"), ("kh", "ख़"), ("gh", "ग़"), ("ph", "फ"), ("bh", "भ"),
        ("th", "थ"), ("dh", "ध"), ("jh", "झ"), ("ng", "ंग"), ("aa", "आ"), ("ee", "ई"),
        ("oo", "ऊ"), ("ai", "ऐ"), ("au", "औ"),
    ]

    ROMAN_SINGLE: dict[str, str] = {
        "a": "अ", "b": "ब", "c": "क", "d": "द", "e": "ए", "f": "फ़", "g": "ग", "h": "ह",
        "i": "इ", "j": "ज", "k": "क", "l": "ल", "m": "म", "n": "न", "o": "ओ", "p": "प",
        "q": "क़", "r": "र", "s": "स", "t": "त", "u": "उ", "v": "व", "w": "व", "x": "क्स",
        "y": "य", "z": "ज़",
    }

    @classmethod
    def _has_devanagari(cls, text: str) -> bool:
        return any("\u0900" <= ch <= "\u097F" for ch in text)

    @classmethod
    def _has_urdu_script(cls, text: str) -> bool:
        return any("\u0600" <= ch <= "\u06FF" for ch in text)

    @classmethod
    def transliterate_urdu_to_devanagari(cls, text: str) -> str:
        out: list[str] = []
        for ch in text:
            out.append(cls.URDU_CHAR_MAP.get(ch, ch))
        return "".join(out)

    @classmethod
    def transliterate_roman_word(cls, word: str) -> str:
        clean = word.lower()
        if clean in cls.NUMBERS_HI:
            return cls.NUMBERS_HI[clean]
        if clean in cls.ROMAN_WORD_DICT:
            return cls.ROMAN_WORD_DICT[clean]
        out: list[str] = []
        i = 0
        n = len(clean)
        while i < n:
            matched = False
            if i + 2 <= n:
                dg = clean[i : i + 2]
                for src, dst in cls.ROMAN_DIGRAPHS:
                    if dg == src:
                        out.append(dst)
                        i += 2
                        matched = True
                        break
            if not matched:
                out.append(cls.ROMAN_SINGLE.get(clean[i], clean[i]))
                i += 1
        return "".join(out)

    @classmethod
    def transliterate_roman_to_devanagari(cls, text: str) -> str:
        tokens = re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]+", text)
        converted: list[str] = []
        for tok in tokens:
            if tok and tok[0].isalnum():
                converted.append(cls.transliterate_roman_word(tok))
            else:
                converted.append(tok.replace(".", "।"))
        return "".join(converted)

    @classmethod
    def normalize_to_devanagari(
        cls,
        text_roman: str = "",
        text_urdu: str = "",
        text_hindi: str = "",
    ) -> str:
        """
        Always outputs clean phonetic Devanagari suitable for Kokoro-82M `lang_code='h'`
        (`espeak-ng -v hi`) while preserving Urdu nuqta consonants & prosodic punctuation.
        """
        if text_hindi and cls._has_devanagari(text_hindi):
            cleaned = text_hindi.strip()
        elif text_roman and text_roman.strip():
            # Clean any stray mixed Perso-Arabic letters inside Roman text first
            mixed = cls.transliterate_urdu_to_devanagari(text_roman.strip()) if cls._has_urdu_script(text_roman) else text_roman.strip()
            cleaned = cls.transliterate_roman_to_devanagari(mixed)
        elif text_urdu and text_urdu.strip():
            cleaned = cls.transliterate_urdu_to_devanagari(text_urdu.strip())
        else:
            cleaned = "नमस्ते।"

        # Expand standalone ASCII digits
        cleaned = re.sub(r"\b(\d+)\b", lambda m: cls.NUMBERS_HI.get(m.group(1), m.group(1)), cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    IPA_TO_VISEME: dict[str, str] = {
        "a": "AA", "ɑ": "AA", "ə": "AA", "ɐ": "AA", "ʌ": "AA", "æ": "AA", "ɦ": "AA", "h": "AA",
        "i": "EE", "ɪ": "EE", "e": "EE", "ɛ": "EE", "j": "EE", "y": "EE",
        "u": "OO", "ʊ": "OO", "w": "OO", "ʋ": "FV",
        "o": "OH", "ɔ": "OH",
        "m": "MBP", "b": "MBP", "p": "MBP",
        "f": "FV", "v": "FV",
        "t": "TDNL", "d": "TDNL", "ʈ": "TDNL", "ɖ": "TDNL", "n": "TDNL", "ɳ": "TDNL", "l": "TDNL",
        "k": "KG", "ɡ": "KG", "g": "KG", "q": "KG", "x": "KG", "ɣ": "KG", "ŋ": "KG",
        "s": "SH", "z": "SH", "ʃ": "SH", "ʂ": "SH", "ʒ": "SH",
        "tʃ": "CH", "dʒ": "CH", "c": "CH", "ɟ": "CH",
        "r": "R", "ɾ": "R", "ɽ": "R",
    }

    @classmethod
    def to_phoneme_viseme_tokens(cls, text: str) -> list[str]:
        """Maps IPA (from Kokoro ps) or Devanagari/Roman text to canonical 12-viseme tokens."""
        ipa_map = cls.IPA_TO_VISEME
        tokens: list[str] = []
        s = text.strip()
        i = 0
        while i < len(s):
            if i + 2 <= len(s) and s[i : i + 2] in ipa_map:
                tokens.append(ipa_map[s[i : i + 2]])
                i += 2
                continue
            ch = s[i].lower()
            if ch in ipa_map:
                tokens.append(ipa_map[ch])
            i += 1
        return tokens
