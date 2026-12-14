"""PhishGuard AI v2 - phishing URL detector with a brand watchlist.

Single self-contained file: lexical features + brand-impersonation checks +
a trained classifier + the web page. The model trains itself on first use.

Local:  python app.py            -> http://127.0.0.1:5000
Hosted: gunicorn app:app
"""
import json
import gzip
import os
import random
import re
import threading
from functools import lru_cache
from urllib.parse import urlparse

import numpy as np
from flask import Flask, jsonify, render_template_string, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. Basic lexical vocabulary
# ---------------------------------------------------------------------------
SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "account", "secure", "update", "confirm",
    "bank", "paypal", "webscr", "ebay", "password", "credential", "wallet",
    "billing", "invoice", "security", "recover", "unlock", "support",
]
SHORTENERS = [
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "cutt.ly", "rb.gy", "shorturl.at",
]
SUSPICIOUS_TLDS = [
    "zip", "review", "country", "kim", "cricket", "science", "work", "party",
    "gq", "link", "top", "xyz", "tk", "ml", "ga", "cf", "men", "loan",
]
IP_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$|^0x[0-9a-fA-F]+$")

# Multi-level public suffixes we care about (longest first when splitting).
PUBLIC_SUFFIXES = {
    "co.ke", "go.ke", "gov.ke", "or.ke", "ac.ke", "ne.ke", "sc.ke", "me.ke",
    "info.ke", "mobi.ke", "name.ke", "biz.ke", "co.ug", "go.ug", "ac.ug",
    "co.tz", "go.tz", "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au",
    "co.za", "com.ng",
}

# ---------------------------------------------------------------------------
# 2. Brand watchlist: the official home of the brands people impersonate.
#    Add or edit entries here - nothing else needs to change.
# ---------------------------------------------------------------------------
OFFICIAL = [
    # --- Kenyan government, banks, telcos, services -------------------------
    {"name": "eCitizen", "domains": ["ecitizen.go.ke"], "aliases": ["ecitizen", "e-citizen"]},
    {"name": "Kenya Revenue Authority", "domains": ["kra.go.ke"], "aliases": ["kra"]},
    {"name": "NTSA", "domains": ["ntsa.go.ke"], "aliases": ["ntsa"]},
    {"name": "HELB", "domains": ["helb.co.ke"], "aliases": ["helb"]},
    {"name": "Kenya Power", "domains": ["kplc.co.ke"], "aliases": ["kplc", "kenyapower"]},
    {"name": "Safaricom", "domains": ["safaricom.co.ke"], "aliases": ["safaricom", "mpesa", "m-pesa"]},
    {"name": "Airtel Kenya", "domains": ["airtel.co.ke"], "aliases": ["airtel"]},
    {"name": "Telkom Kenya", "domains": ["telkom.co.ke"], "aliases": ["telkom"]},
    {"name": "Equity Bank", "domains": ["equitybank.co.ke"], "aliases": ["equitybank", "equity"]},
    {"name": "KCB Bank", "domains": ["kcbgroup.com", "kcb.co.ke"], "aliases": ["kcb"]},
    {"name": "Co-operative Bank", "domains": ["co-opbank.co.ke"], "aliases": ["coopbank", "co-opbank"]},
    {"name": "NCBA", "domains": ["ncbagroup.com"], "aliases": ["ncba"]},
    {"name": "Absa Kenya", "domains": ["absa.co.ke"], "aliases": ["absa"]},
    {"name": "Stanbic Bank", "domains": ["stanbicbank.co.ke"], "aliases": ["stanbic"]},
    {"name": "DTB Kenya", "domains": ["dtbafrica.com"], "aliases": ["dtb", "dtbafrica"]},
    {"name": "Family Bank", "domains": ["familybank.co.ke"], "aliases": ["familybank"]},
    {"name": "I&M Bank", "domains": ["imbank.co.ke"], "aliases": ["imbank"]},
    {"name": "NHIF", "domains": ["nhif.or.ke"], "aliases": ["nhif"]},
    {"name": "IEBC", "domains": ["iebc.or.ke"], "aliases": ["iebc"]},
    {"name": "Kenya Airways", "domains": ["kenya-airways.com"], "aliases": ["kenyaairways"]},
    {"name": "Jambojet", "domains": ["jambojet.com"], "aliases": ["jambojet"]},
    {"name": "KUCCPS", "domains": ["kuccps.ac.ke"], "aliases": ["kuccps"]},
    {"name": "Kirinyaga University", "domains": ["kyu.ac.ke"], "aliases": ["kyu"]},
    {"name": "University of Nairobi", "domains": ["uonbi.ac.ke"], "aliases": ["uonbi"]},
    {"name": "Kenya Red Cross", "domains": ["redcross.or.ke"], "aliases": ["redcross"]},
    {"name": "Teachers Service Commission", "domains": ["tsc.go.ke"], "aliases": ["tsc"]},
    {"name": "Kenya Police", "domains": ["kenyapolice.go.ke"], "aliases": ["kenyapolice"]},
    {"name": "Judiciary of Kenya", "domains": ["judiciary.go.ke"], "aliases": ["judiciary"]},
    {"name": "Parliament of Kenya", "domains": ["parliament.go.ke"], "aliases": ["parliament"]},
    {"name": "Nairobi County", "domains": ["nairobi.go.ke"], "aliases": ["nairobicounty"]},
    {"name": "Mombasa County", "domains": ["mombasa.go.ke"], "aliases": ["mombasacounty"]},
    {"name": "Kiambu County", "domains": ["kiambu.go.ke"], "aliases": ["kiambucounty"]},
    {"name": "Nakuru County", "domains": ["nakuru.go.ke"], "aliases": ["nakurucounty"]},
    {"name": "Kenya Wildlife Service", "domains": ["kws.go.ke"], "aliases": ["kws"]},
    {"name": "Kenya Ports Authority", "domains": ["kpa.co.ke"], "aliases": ["kpa"]},
    {"name": "Kenya Railways", "domains": ["krc.co.ke"], "aliases": ["kenyarailways"]},
    {"name": "EPRA", "domains": ["epra.go.ke"], "aliases": ["epra"]},
    {"name": "NEMA", "domains": ["nema.go.ke"], "aliases": ["nema"]},
    {"name": "KEMRI", "domains": ["kemri.org"], "aliases": ["kemri"]},
    {"name": "KICD", "domains": ["kicd.ac.ke"], "aliases": ["kicd"]},
    {"name": "Office of the DPP", "domains": ["dpp.go.ke"], "aliases": ["dppkenya"]},
    {"name": "KEPHIS", "domains": ["kephis.org"], "aliases": ["kephis"]},
    {"name": "Kenya Forest Service", "domains": ["kenyaforestservice.org"], "aliases": ["kenyaforest"]},
    {"name": "Kenyatta National Hospital", "domains": ["knh.or.ke"], "aliases": ["knh"]},
    {"name": "Nairobi Water", "domains": ["nairobiwater.co.ke"], "aliases": ["nairobiwater"]},
    {"name": "Jumia Kenya", "domains": ["jumia.co.ke"], "aliases": ["jumia"]},
    {"name": "Naivas", "domains": ["naivas.co.ke"], "aliases": ["naivas"]},
    {"name": "Quickmart", "domains": ["quickmart.co.ke"], "aliases": ["quickmart"]},
    {"name": "Carrefour Kenya", "domains": ["carrefour.co.ke", "carrefour.com"], "aliases": ["carrefour"]},
    {"name": "Tala", "domains": ["tala.co.ke"], "aliases": ["talakenya"]},
    {"name": "M-KOPA", "domains": ["m-kopa.com"], "aliases": ["mkopa"]},
    {"name": "East African Breweries", "domains": ["eabl.com"], "aliases": ["eabl", "tusker"]},
    {"name": "Nation Media Group", "domains": ["nation.africa"], "aliases": ["nationmedia"]},
    {"name": "Standard Group", "domains": ["standardmedia.co.ke"], "aliases": ["standardmedia"]},
    {"name": "Royal Media Services", "domains": ["royalmedia.co.ke"], "aliases": ["royalmedia"]},
    {"name": "Citizen TV", "domains": ["citizen.digital"], "aliases": ["citizentv"]},
    {"name": "Sidian Bank", "domains": ["sidianbank.co.ke"], "aliases": ["sidian"]},
    {"name": "Standard Chartered Kenya", "domains": ["sc.com"], "aliases": ["stanchart", "standardchartered"]},
    {"name": "Premier Bank Kenya", "domains": ["premierbank.co.ke"], "aliases": ["premierbank"]},
    {"name": "Gulf African Bank", "domains": ["gulfafricanbank.com"], "aliases": ["gulfafrican"]},
    {"name": "Unaitas", "domains": ["unaitas.com"], "aliases": ["unaitas"]},
    {"name": "Britam", "domains": ["britam.com"], "aliases": ["britam"]},
    {"name": "Jubilee Insurance", "domains": ["jubileeinsurance.com"], "aliases": ["jubileeinsurance"]},
    {"name": "Old Mutual Kenya", "domains": ["oldmutual.co.ke"], "aliases": ["oldmutual"]},
    {"name": "HFC Kenya", "domains": ["hfgroup.co.ke"], "aliases": ["hfgroup"]},
    {"name": "SportPesa", "domains": ["sportpesa.com"], "aliases": ["sportpesa"]},
    {"name": "Betika", "domains": ["betika.com"], "aliases": ["betika"]},

    {"name": "Kenyatta University", "domains": ["ku.ac.ke"], "aliases": []},
    {"name": "JKUAT", "domains": ["jkuat.ac.ke"], "aliases": ["jkuat"]},
    {"name": "Moi University", "domains": ["mu.ac.ke"], "aliases": []},
    {"name": "Egerton University", "domains": ["egerton.ac.ke"], "aliases": ["egerton"]},
    {"name": "Strathmore University", "domains": ["strathmore.edu"], "aliases": ["strathmore"]},
    {"name": "USIU Africa", "domains": ["usiu.ac.ke"], "aliases": ["usiu"]},
    # --- Global brands -----------------------------------------------------
    {"name": "PayPal", "domains": ["paypal.com", "paypal.me", "paypalobjects.com", "paypal-community.com"], "aliases": ["paypal"]},
    {"name": "Facebook", "domains": ["facebook.com", "facebook.net", "fb.com", "fbcdn.net", "instagram.com", "cdninstagram.com", "whatsapp.com", "whatsapp.net"], "aliases": ["facebook"]},
    {"name": "WhatsApp", "domains": ["whatsapp.com"], "aliases": ["whatsapp"]},
    {"name": "Google", "cc": True, "domains": ["google.com", "google.co.ke", "google.co.ug", "googleapis.com", "googleusercontent.com", "googlesyndication.com", "google-analytics.com", "googletagmanager.com", "gstatic.com", "youtube.com", "ytimg.com", "ggpht.com", "gmail.com", "android.com"], "aliases": ["google"]},
    {"name": "Gmail", "domains": ["gmail.com"], "aliases": ["gmail"]},
    {"name": "Microsoft", "domains": ["microsoft.com", "live.com", "outlook.com", "microsoftonline.com", "office.com", "office365.com", "bing.com", "msn.com", "azure.com", "sharepoint.com", "windowsupdate.com", "msedge.net"], "aliases": ["microsoft", "outlook", "office365"]},
    {"name": "Apple", "domains": ["apple.com", "icloud.com", "mzstatic.com", "apple-dns.net"], "aliases": ["apple", "icloud"]},
    {"name": "Amazon", "cc": True, "domains": ["amazon.com", "amazon.co.uk", "amazon.de", "amazonaws.com", "media-amazon.com", "amazon-adsystem.com"], "aliases": ["amazon"]},
    {"name": "Netflix", "domains": ["netflix.com", "nflxvideo.net", "nflximg.net", "nflxext.com"], "aliases": ["netflix"]},
    {"name": "Instagram", "domains": ["instagram.com"], "aliases": ["instagram"]},
    {"name": "TikTok", "domains": ["tiktok.com", "tiktokcdn.com", "tiktokv.com"], "aliases": ["tiktok"]},
    {"name": "Binance", "domains": ["binance.com"], "aliases": ["binance"]},
    {"name": "DHL", "cc": True, "domains": ["dhl.com"], "aliases": ["dhl"]},
    {"name": "Booking.com", "domains": ["booking.com"], "aliases": ["booking"]},
    {"name": "LinkedIn", "domains": ["linkedin.com", "licdn.com"], "aliases": ["linkedin"]},
    {"name": "Dropbox", "domains": ["dropbox.com"], "aliases": ["dropbox"]},
    {"name": "Adobe", "domains": ["adobe.com", "adobelogin.com", "adobe-dns.com", "typekit.net"], "aliases": ["adobe"]},
    {"name": "Steam", "domains": ["steampowered.com", "steamcommunity.com", "steamstatic.com", "steamcontent.com"], "aliases": ["steam"]},
]

# Shared platforms where ordinary people publish pages; a brand word in the
# sub-domain there is usually a blog, not an impersonation.
HOSTING_DOMAINS = {
    "blogspot.com", "blogspot.co.ke", "wordpress.com", "github.io",
    "medium.com", "wixsite.com", "weebly.com", "netlify.app", "vercel.app",
    "web.app", "firebaseapp.com", "godaddysites.com", "tumblr.com",
    "substack.com", "quora.com", "linkedin.com", "facebook.com",
}

HOMOGLYPH_MAP = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a",
                               "5": "s", "7": "t", "8": "b", "9": "g"})

GENERIC_TLDS = {"com", "org", "net", "io", "co", "info", "biz"}
ALLOWED_CC = {"ke", "ug", "tz", "za", "ng", "uk", "ie", "in", "au", "ca",
              "fr", "de", "es", "it", "nl", "be", "ae", "sa", "jp", "br", "mx"}

FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "num_dots", "num_hyphens",
    "num_at", "num_question", "num_equal", "num_ampersand", "num_percent",
    "num_slash", "num_digits", "digit_ratio", "num_subdomains", "uses_https",
    "has_ip", "has_at", "has_port", "host_has_hyphen", "is_shortened",
    "suspicious_tld", "num_suspicious_words", "has_double_slash_path",
    "official_domain_match", "brand_token_present", "brand_wrong_domain",
    "brand_typosquat", "brand_homoglyph", "min_brand_distance",
]

# ---------------------------------------------------------------------------
# 3. Helpers: split the host into suffix / name, measure similarity
# ---------------------------------------------------------------------------
def split_host(host):
    """Return (registrable_domain, labels, base_name, suffix)."""
    labels = [p for p in (host or "").split(".") if p]
    if len(labels) < 2:
        return host, labels, (labels[0] if labels else ""), ""
    for n in (3, 2):
        if len(labels) > n and ".".join(labels[-n:]) in PUBLIC_SUFFIXES:
            suffix = ".".join(labels[-n:])
            reg = ".".join(labels[-(n + 1):])
            return reg, labels, labels[-(n + 1)], suffix
    return ".".join(labels[-2:]), labels, labels[-2], labels[-1]


def levenshtein(a, b, limit=3):
    """Edit distance where swapping two neighbouring letters costs 1."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    rows = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        rows[i][0] = i
    for j in range(len(b) + 1):
        rows[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            rows[i][j] = min(rows[i - 1][j] + 1, rows[i][j - 1] + 1,
                             rows[i - 1][j - 1] + cost)
            if (i > 1 and j > 1 and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]):
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[len(a)][len(b)]


def dehomoglyph(text):
    return text.translate(HOMOGLYPH_MAP).replace("rn", "m").replace("vv", "w")


def netloc_has_at(url):
    """True when the part before the first slash contains an @ sign."""
    raw = (url or "").strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "http://" + raw
    try:
        return "@" in (urlparse(raw).netloc or "")
    except Exception:
        return False


def fake_government_domain(url):
    """True when an address pretends to be Kenyan government but is not *.go.ke."""
    host = hostname_of(url)
    if not host or IP_RE.match(host):
        return False
    suffix = split_host(host)[3]
    if (host.endswith(".go.ke") or host.endswith(".gov.ke")
            or suffix.endswith("gov") or suffix.endswith("gov.uk")
            or re.search(r"\.gov(\.[a-z]{2})?$", host)
            or host.endswith(".gob.mx") or host.endswith(".gouv.fr")
            or host.endswith(".govt.nz") or host.endswith(".gc.ca")):
        return False
    cleaned = host.replace("government", "").replace("govern", "")
    flat = re.sub(r"[^a-z0-9]", "", cleaned)
    tokens = [t for t in re.split(r"[^a-z0-9]+", cleaned) if t]
    # "gov" only counts when it is not the opening letters of a normal word
    return ("gok" in flat or "goke" in flat or "gokke" in flat
            or "gov" in flat[2:] or "gov" in tokens)


def hostname_of(url):
    raw = (url or "").strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "http://" + raw
    try:
        return (urlparse(raw).hostname or "").lower().rstrip(".")
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 4. Brand-impersonation analysis (the new knowledge layer)
# ---------------------------------------------------------------------------
STOP_WORDS = {"msedge", "azure", "bing", "msn", "sharepoint", "gstatic",
              "ytimg", "ggpht", "mzstatic", "licdn", "tiktokcdn", "tiktokv",
              "nflxvideo", "nflximg", "nflxext", "adobelogin", "paypalobjects",
              "amazonaws", "microsoftonline", "windowsupdate", "office365",
              "googleapis", "googleusercontent", "googlesyndication", "gmail",
              "android", "youtube", "icloud", "outlook", "steamcontent",
              "live", "office", "home", "news", "mail", "shop", "play",
              "media", "digital", "group", "africa", "google", "apple",
              "amazon", "netflix", "adobe", "steam", "binance", "booking",
              "dropbox", "microsoft", "safaricom", "standard", "citizen",
              "family", "equity", "premier", "jubilee", "britam", "unaitas"}

_ALIAS_INDEX = None


def _alias_index():
    """Flatten every brand name once, so each URL is checked quickly."""
    global _ALIAS_INDEX
    if _ALIAS_INDEX is None:
        items = []
        for b in OFFICIAL:
            names = list(b["aliases"])
            for d in b["domains"]:
                extra = split_host(d)[2].replace("-", "")
                if (extra and len(extra) >= 4 and extra not in STOP_WORDS
                        and extra not in [x.replace("-", "") for x in names]):
                    names.append(extra)
            for nm in names:
                a = nm.replace("-", "")
                if a:
                    items.append((a, b))
        _ALIAS_INDEX = items
    return _ALIAS_INDEX


@lru_cache(maxsize=20000)
def _brand_signals_host(host):
    out = {"official": 0, "mismatch": 0, "typo": 0, "homoglyph": 0,
           "brand": "", "min_dist": 10, "reasons": []}
    if not host or IP_RE.match(host):
        return out

    reg, labels, base, suffix = split_host(host)
    flat = re.sub(r"[^a-z0-9]", "", host)
    flat_soft = dehomoglyph(flat)
    tokens = [t for t in re.split(r"[^a-z0-9]+", host) if t]

    # (a) Exact official domain, or any subdomain of it -> trusted.
    for b in OFFICIAL:
        for d in b["domains"]:
            if host == d or host.endswith("." + d):
                out.update(official=1, brand=b["name"])
                out["reasons"].append(
                    "The hostname is the official %s domain (%s)." % (b["name"], d))
                return out
            if b.get("cc") and _is_country_variant(host, split_host(d)[2]):
                out.update(official=1, brand=b["name"])
                out["reasons"].append(
                    "The hostname is a country version of the official %s domain "
                    "(%s), which belongs to the same organisation." % (b["name"], d))
                return out

    # (a2) Page on a shared platform (blog, portfolio) with no login wording.
    if reg in HOSTING_DOMAINS and not any(w in host for w in SUSPICIOUS_WORDS):
        out["reasons"].append(
            "The address is an ordinary page on a shared platform (%s), not a "
            "brand domain, and it contains no login or payment wording." % reg)
        return out

    # (b) Brand mentioned but the domain is not the official one.
    best = None  # (priority, brand, distance, kind, alias)
    pieces = []
    if len(base) >= 4:
        pieces.append(base.replace("-", ""))
    pieces += [t for t in re.split(r"[^a-z0-9]+", base) if len(t) >= 6]
    first = base[:1]

    for a, b in _alias_index():
        kind = None
        if len(a) >= 3 and a in tokens:
            kind = "mismatch"
        elif len(a) >= 4 and _brand_next_to_wording(a, flat):
            kind = "mismatch"
        elif len(a) >= 4 and a in flat_soft and a not in flat:
            kind = "homoglyph"
        dist = 99
        if kind is None and len(a) >= 4 and (a[:1] == first or a[-1:] == base[-1:]):
            dists = [levenshtein(pc, a) for pc in pieces
                     if abs(len(pc) - len(a)) <= 1 and length_match_ok(pc, a)] if pieces else []
            dist = min(dists) if dists else 99
            if dist == 1 and len(a) >= 5 and not _too_loose(base, a, dist):
                kind = "typo"
        if kind:
            score = 0 if kind == "mismatch" else (1 if kind == "homoglyph" else 2)
            if best is None or score < best[0]:
                best = (score, b, min(dist, 10), kind, a)

    if best:
        _, brand, dist, kind, alias = best
        domains = ", ".join(brand["domains"])
        out["brand"] = brand["name"]
        if kind == "mismatch":
            out["mismatch"] = 1
            out["reasons"].append(
                "The address mentions %s, but the official address is %s, not %s."
                % (brand["name"], domains, reg))
        elif kind == "homoglyph":
            out["mismatch"] = 1
            out["homoglyph"] = 1
            out["reasons"].append(
                "The address imitates %s by swapping letters for look-alike digits "
                "(0/1/3/4/5/7 for o/l/e/a/s/t). Official address: %s."
                % (brand["name"], domains))
        else:
            out["typo"] = 1
            out["reasons"].append(
                "The name '%s' is %d letter(s) away from the official %s name "
                "'%s' - a possible spelling imitation (missing, added or swapped letter). Official address: %s."
                % (base, dist, brand["name"], alias, domains))
    return out


CC_MIDDLE = {"com", "co", "or", "net", "go", "ac", "gov", "edu"}


def _is_country_variant(host, official_name):
    """google.co.ke, google.com.vn, amazon.de ... share the brand label."""
    labels = [x for x in host.split(".") if x]
    if official_name not in labels:
        return False
    rest = labels[labels.index(official_name) + 1:]
    if not rest or len(rest[-1]) != 2:
        return False
    return all(r in CC_MIDDLE for r in rest[:-1])


VOWELS = "aeiou"


def length_match_ok(piece, alias):
    if len(piece) == len(alias):
        return True
    if len(alias) < 6:
        return False
    if len(piece) < len(alias):
        return piece != alias[1:]
    # Added letter must be the repeated letter that actually restores the alias.
    return any(piece[i] == piece[i-1] and piece[:i] + piece[i+1:] == alias
               for i in range(1, len(piece)))


def _too_loose(base, alias, dist):
    """Reject short or vowel-only look-alikes (bild/kicd, notion/nation)."""
    if len(alias) <= 5 and dist > 1:
        return True
    if len(alias) <= 5 and len(base) != len(alias):
        return True
    if dist == 1 and len(base) == len(alias):
        diff = [i for i in range(len(base)) if base[i] != alias[i]]
        if len(diff) == 1:
            i = diff[0]
            if base[i] in VOWELS and alias[i] in VOWELS:
                return True
    return False


LURE_WORDS = ("login", "signin", "logon", "verify", "verification", "secure",
              "account", "update", "confirm", "billing", "unlock", "security",
              "password", "wallet", "support", "recover", "payment", "pay")


def _brand_next_to_wording(alias, flat):
    """The brand appears glued to or beside a login/payment word."""
    start = flat.find(alias)
    while start != -1:
        tail = flat[start + len(alias):]
        head = flat[:start]
        if any(tail.startswith(w) for w in LURE_WORDS):
            return True
        if any(head.endswith(w) for w in LURE_WORDS):
            return True
        start = flat.find(alias, start + 1)
    return False


def brand_signals(url):
    out = _brand_signals_host(hostname_of(url))
    return {"official": out["official"], "mismatch": out["mismatch"],
            "typo": out["typo"], "homoglyph": out["homoglyph"],
            "brand": out["brand"], "min_dist": out["min_dist"],
            "reasons": list(out["reasons"])}


# ---------------------------------------------------------------------------
# 5. Feature extraction (23 lexical + 6 brand features = 29)
# ---------------------------------------------------------------------------
def extract_features(url):
    raw = (url or "").strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw_for_parse = "http://" + raw
    else:
        raw_for_parse = raw
    parsed = urlparse(raw_for_parse)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    lower = raw.lower()
    digits = sum(c.isdigit() for c in raw)
    _, labels, base, suffix = split_host(host)
    try:
        port = parsed.port
    except ValueError:
        port = None
    signals = brand_signals(raw)

    return {
        "url_length": len(raw),
        "hostname_length": len(host),
        "path_length": len(path),
        "num_dots": raw.count("."),
        "num_hyphens": raw.count("-"),
        "num_at": raw.count("@"),
        "num_question": raw.count("?"),
        "num_equal": raw.count("="),
        "num_ampersand": raw.count("&"),
        "num_percent": raw.count("%"),
        "num_slash": raw.count("/"),
        "num_digits": digits,
        "digit_ratio": round(digits / len(raw), 4) if raw else 0.0,
        "num_subdomains": max(len(labels) - 2, 0) if suffix else max(len(labels) - 1, 0),
        "uses_https": 1 if parsed.scheme == "https" else 0,
        "has_ip": 1 if IP_RE.match(host) else 0,
        "has_at": 1 if "@" in raw else 0,
        "has_port": 1 if port else 0,
        "host_has_hyphen": 1 if "-" in host else 0,
        "is_shortened": 1 if any(s == host or host.endswith("." + s) for s in SHORTENERS) else 0,
        "suspicious_tld": 1 if suffix in SUSPICIOUS_TLDS else 0,
        "num_suspicious_words": sum(w in lower for w in SUSPICIOUS_WORDS),
        "has_double_slash_path": 1 if "//" in path else 0,
        "official_domain_match": signals["official"],
        "brand_token_present": 1 if signals["brand"] else 0,
        "brand_wrong_domain": signals["mismatch"],
        "brand_typosquat": signals["typo"],
        "brand_homoglyph": signals["homoglyph"],
        "min_brand_distance": signals["min_dist"],
    }


def vector(url):
    f = extract_features(url)
    return [float(f[n]) for n in FEATURE_NAMES]


# ---------------------------------------------------------------------------
# 6. Training data (synthetic sample - swap in real data for submission)
# ---------------------------------------------------------------------------
LEGIT_DOMAINS = [
    "google.com", "youtube.com", "facebook.com", "wikipedia.org", "amazon.com",
    "linkedin.com", "github.com", "microsoft.com", "apple.com", "netflix.com",
    "reddit.com", "stackoverflow.com", "bbc.com", "cnn.com", "paypal.com",
    "dropbox.com", "spotify.com", "adobe.com", "mozilla.org", "python.org",
    "ubuntu.com", "cloudflare.com", "nation.africa", "standardmedia.co.ke",
    "ecitizen.go.ke", "kra.go.ke", "safaricom.co.ke", "ku.ac.ke", "kyu.ac.ke",
]
LEGIT_PATHS = [
    "", "/", "/about", "/contact", "/products", "/blog/2026/news",
    "/help/faq", "/search?q=technology", "/user/profile", "/docs/intro",
    "/articles/latest", "/pricing", "/support", "/services/payments",
]
SUBS = ["www", "accounts", "selfservice", "portal", "services", "eservices"]
SUS_WORDS = ["login", "verify", "secure", "account", "update", "confirm",
             "signin", "webscr", "billing", "unlock", "security"]
BAD_TLDS = ["tk", "ml", "ga", "cf", "gq", "xyz", "top", "zip", "work", "loan"]
LOOKALIKE_TLDS = ["net", "com", "co.ke", "online", "site", "info", "org"]
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


def build_dataset(n_each=900, seed=42):
    rnd = random.Random(seed)

    def rs(n):
        return "".join(rnd.choice(ALPHABET) for _ in range(n))

    def legit():
        if rnd.random() < 0.30:
            b = rnd.choice(OFFICIAL)
            d = rnd.choice(b["domains"])
            sub = rnd.choice(SUBS)
            return "https://%s.%s%s" % (sub, d, rnd.choice(LEGIT_PATHS))
        dom = rnd.choice(LEGIT_DOMAINS)
        path = rnd.choice(LEGIT_PATHS)
        scheme = "https" if rnd.random() < 0.85 else "http"
        sub = "www." if rnd.random() < 0.5 else ""
        u = "%s://%s%s%s" % (scheme, sub, dom, path)
        r = rnd.random()
        if r < 0.07:
            u = "%s://%s%s%s?session=%s&ref=%s" % (scheme, sub, dom, path, rs(14), rs(8))
        elif r < 0.12:
            u = "https://account-%s.%s/%s" % (rs(4), dom, rnd.choice(SUS_WORDS))
        elif r < 0.15:
            u = "https://%s/%s?id=%s" % (dom, rnd.choice(SUS_WORDS), rs(9))
        return u

    def phish():
        kind = rnd.random()
        word = rnd.choice(SUS_WORDS)
        brand = rnd.choice(OFFICIAL)
        d = rnd.choice(brand["domains"])
        base, suffix = split_host(d)[2], split_host(d)[3]
        if kind < 0.30:
            # same name, wrong suffix  (ecitizen.net, safaricom-support.com)
            pool = [t for t in LOOKALIKE_TLDS if t != suffix and t != d]
            t = rnd.choice(pool) if pool else "net"
            pre = "" if rnd.random() < 0.6 else "-" + word
            return "http://%s%s.%s/%s" % (base, pre, t, word)
        if kind < 0.45:
            # typosquat: swap two letters of the official name
            chars = list(base)
            i = rnd.randrange(len(chars) - 1)
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            return "https://%s%s.%s/%s" % ("".join(chars),
                                           "" if rnd.random() < 0.6 else "-" + word,
                                           suffix, word)
        if kind < 0.58:
            # homoglyph: digits instead of letters (3citizen, ec1tizen)
            swap = {"e": "3", "i": "1", "o": "0", "a": "4", "s": "5"}
            chars = list(base)
            spots = [i for i, c in enumerate(chars) if c in swap]
            if spots:
                for i in rnd.sample(spots, max(1, min(2, len(spots)))):
                    chars[i] = swap[chars[i]]
            return "https://%s.%s/%s" % ("".join(chars), suffix, word)
        if kind < 0.66:
            # the @ decoy trick
            return "http://%s.com@%s.%s/%s" % (base, rs(9), rnd.choice(BAD_TLDS), word)
        if kind < 0.72:
            # brand buried under another domain
            return "http://%s.%s.%s/%s" % (base, rs(6), rnd.choice(BAD_TLDS), word)
        if kind < 0.86:
            # official-looking prefix stacked on a bad suffix
            return "http://%s.%s.%s/%s?id=%s" % (d, rs(5), rnd.choice(BAD_TLDS), word, rs(8))
        ip = ".".join(str(rnd.randint(1, 255)) for _ in range(4))
        return "http://%s/%s/%s.php?account=%s" % (ip, base, word, rs(8))

    rows, seen = [], set()
    while sum(1 for r in rows if r[1] == 0) < n_each:
        u = legit()
        if u not in seen:
            seen.add(u)
            rows.append((u, 0))
    while sum(1 for r in rows if r[1] == 1) < n_each:
        u = phish()
        if u not in seen:
            seen.add(u)
            rows.append((u, 1))
    rnd.shuffle(rows)
    # ~3% label noise keeps the metrics realistic instead of an artificial 100%
    rows = [(u, 1 - lab if rnd.random() < 0.03 else lab) for u, lab in rows]
    return rows


# ---------------------------------------------------------------------------
# 7. Training (once, lazily, then cached in memory)
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_state = {"bundle": None, "error": None}


DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "phish_dataset.txt.gz")


def load_rows():
    rows=[]
    with gzip.open(DATA_FILE, 'rt', encoding='utf-8') as fh:
        for line in fh:
            lab, url=line.rstrip('\n').split('\t',1)
            if lab in ('0','1'):
                rows.append((url, int(lab)))
    if len(rows)<500:
        raise RuntimeError('The base dataset is missing or incomplete.')
    return rows, 'Inherited 16,000-URL snapshot; original labels not independently re-audited'


def local_rows():
    path=os.path.join(os.path.dirname(__file__), 'kenya_training.json')
    if not os.path.exists(path):
        raise RuntimeError('Please upload kenya_training.json beside app.py.')
    with open(path, encoding='utf-8') as fh:
        records=json.load(fh)
    return [(r['url'],int(r['label'])) for r in records]


def metrics(y, pred):
    return {'accuracy': float(accuracy_score(y,pred)),
            'precision': float(precision_score(y,pred,zero_division=0)),
            'recall': float(recall_score(y,pred,zero_division=0)),
            'f1': float(f1_score(y,pred,zero_division=0)),
            'confusion_matrix': confusion_matrix(y,pred,labels=[0,1]).tolist()}


def train_model():
    rows,source=load_rows()
    # Domain-disjoint test split FIRST; no local copy may cross into training.
    X=np.array([vector(u) for u,_ in rows],dtype=float)
    y=np.array([v for _,v in rows])
    groups=np.array([split_host(hostname_of(u))[0] for u,_ in rows])
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
    ti,vi=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=17).split(X[tr],y[tr],groups[tr]))
    train_idx,val_idx=tr[ti],tr[vi]
    excluded=set(groups[te])|set(groups[val_idx])
    loc=[(u,v) for u,v in local_rows() if split_host(hostname_of(u))[0] not in excluded]
    XL=np.array([vector(u) for u,_ in loc]); yL=np.array([v for _,v in loc])
    candidates={
        'Random Forest': RandomForestClassifier(n_estimators=160,random_state=42,n_jobs=1),
        'Logistic Regression': make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500))}
    scores=[]
    for name,model in candidates.items():
        model.fit(np.vstack([X[train_idx],XL]),np.concatenate([y[train_idx],yL]))
        scores.append((f1_score(y[val_idx],model.predict(X[val_idx])),name,model))
    _,name,chosen=max(scores,key=lambda item:item[0])
    # Fixed baseline and localization comparison on EXACTLY the same unseen domains.
    baseline=RandomForestClassifier(n_estimators=160,random_state=42,n_jobs=1)
    baseline.fit(X[tr],y[tr])
    local_final=[(u,v) for u,v in local_rows() if split_host(hostname_of(u))[0] not in set(groups[te])]
    XF=np.array([vector(u) for u,_ in local_final]); yf=np.array([v for _,v in local_final])
    chosen.fit(np.vstack([X[tr],XF]),np.concatenate([y[tr],yf]))
    evaluation=metrics(y[te],chosen.predict(X[te]))
    baseline_eval=metrics(y[te],baseline.predict(X[te]))
    report={'evaluation':evaluation,'baseline_same_test':baseline_eval,
            'test_rows':len(te),'base_train_rows':len(tr),'local_train_rows':len(local_final),
            'domain_overlap':len(set(groups[tr]) & set(groups[te])),
            'selection':'F1 on domain-disjoint validation split; test not used for model selection',
            'candidate_validation_f1':{n:float(v) for v,n,_ in scores}}
    return {'model':chosen,'name':name,'accuracy':evaluation['accuracy'],'f1':evaluation['f1'],
            'recall':evaluation['recall'],'source':source + ' + explicitly generated Kenya-focused augmentation',
            'rows':len(tr)+len(local_final),'report':report}


def get_bundle():
    if _state["bundle"] is not None:
        return _state["bundle"]
    if _state["error"] is not None:
        raise RuntimeError(_state["error"])
    with _lock:
        if _state["bundle"] is None:
            try:
                _state["bundle"] = train_model()
            except Exception as exc:
                _state["error"] = "Training failed: %s" % exc
                raise
    return _state["bundle"]


# ---------------------------------------------------------------------------
# 8. Decision: brand watchlist first, machine learning for everything else
# ---------------------------------------------------------------------------
def classify(url):
    bundle = get_bundle()
    feats = extract_features(url)
    X = np.array([[float(feats[n]) for n in FEATURE_NAMES]])
    ml_label = int(bundle["model"].predict(X)[0])
    try:
        proba = float(bundle["model"].predict_proba(X)[0][ml_label])
    except Exception:
        proba = 1.0
    ml_conf = round(proba * 100, 2)
    signals = brand_signals(url)

    label, confidence, decided, reasons = ml_label, ml_conf, "machine learning", []

    if signals["official"]:
        label, confidence = 0, max(ml_conf if ml_label == 0 else 0.0, 97.5)
        decided = "brand watchlist"
        reasons = signals["reasons"] + [
            "Sub-domains of an official domain keep the same owner."]
    elif fake_government_domain(url):
        label, confidence = 1, max(ml_conf if ml_label == 1 else 0.0, 95.0)
        decided = "government-domain rule"
        reasons = ["The hostname contains government-style wording outside a recognized government suffix. This address "
                   "imitates that style without belonging to government."]
    elif netloc_has_at(url):
        label, confidence = 1, max(ml_conf if ml_label == 1 else 0.0, 96.5)
        decided = "URL structure rule"
        reasons = ["Everything before the @ sign is a decoy: the browser really "
                   "visits the part after it, so the familiar name is a disguise."]
    elif signals["mismatch"] or signals["typo"]:
        label = 1
        confidence = max(ml_conf if ml_label == 1 else 0.0, 96.5)
        decided = "brand watchlist"
        reasons = signals["reasons"] + [
            "Brand impersonation is a common phishing technique."]
    else:
        if ml_label == 1:
            reasons = ["The URL structure matches patterns learned from known phishing links."]
        else:
            reasons = ["The URL structure looks like ordinary legitimate addresses."]

    parsed=urlparse(url if '://' in url else 'https://'+url)
    host=hostname_of(url)
    checks=[]
    checks.append({'title':'Actual destination', 'detail':host,
                   'state':'neutral'})
    if signals['official']:
        checks.append({'title':'Known domain match','detail':signals['reasons'][0], 'state':'good'})
    elif signals['mismatch'] or signals['typo'] or signals['homoglyph']:
        checks.append({'title':'Brand / spelling mismatch','detail':' '.join(signals['reasons']), 'state':'bad'})
    else:
        checks.append({'title':'Brand check','detail':'No exact official-domain match or detected brand imitation. This does not prove the site is safe.', 'state':'neutral'})
    checks.append({'title':'HTTPS','detail':('Encrypted connection format detected; phishing sites can also use HTTPS.' if feats['uses_https'] else 'No HTTPS scheme: connection may not be encrypted. This alone does not prove phishing.'), 'state':'neutral' if feats['uses_https'] else 'warn'})
    if feats['has_at']:
        checks.append({'title':'Hidden destination','detail':'The @ separator can hide the real destination after it.', 'state':'bad'})
    if feats['has_ip']:
        checks.append({'title':'IP address host','detail':'A numeric address is used rather than a normal domain; this can occur in phishing or legitimate internal tools.', 'state':'warn'})
    if feats['is_shortened']:
        checks.append({'title':'Shortened link','detail':'The final destination is not visible. Redirects are not followed by this tool.', 'state':'warn'})
    if feats['suspicious_tld']:
        checks.append({'title':'Domain suffix','detail':'This suffix appears on the risk-indicator list; the suffix alone is not proof of fraud.', 'state':'warn'})
    words=[w for w in SUSPICIOUS_WORDS if w in url.lower()]
    if words:
        checks.append({'title':'Sensitive-action wording','detail':'URL contains: '+', '.join(words)+'. Genuine services also use these terms; context matters.', 'state':'warn'})
    checks.append({'title':'AI model signal','detail':bundle['name']+' predicted '+('phishing' if ml_label else 'legitimate')+' with '+str(ml_conf)+'% model probability for that class. This is not a calibrated guarantee of safety.', 'state':'neutral'})
    checks.append({'title':'Final decision route','detail':('The final verdict is determined by a brand / structure rule, rather than the model probability alone.' if decided != 'machine learning' else 'No overriding rule fired; the final result follows the model.'), 'state':'neutral'})
    action=('Do not enter passwords, ID details or M-Pesa PINs. Open the service through its official app or a separately verified address.' if label else 'No strong URL warning was found. Verify unexpected login or payment requests independently before entering sensitive details.')
    return {
        "checks":checks,"action":action,"hostname":host,"model_label":ml_label,
        "model_probability":ml_conf,"score_type":"model probability" if decided=='machine learning' else 'rule-based decision',
        "url": url,
        "label": label,
        "verdict": "phishing" if label == 1 else "legitimate",
        "confidence": round(float(confidence), 2),
        "model": bundle["name"],
        "decided_by": decided,
        "brand": signals["brand"],
        "reasons": reasons,
        "features": feats,
    }



# Cybersecurity-themed, script-free interface. User inputs are Jinja-escaped.
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16384
PAGE = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>PhishGuard AI | URL threat analysis</title><style>
:root{color-scheme:dark;--bg:#060c12;--panel:#0d1822;--line:#24343f;--green:#70ffc4;--cyan:#65d8ff;--muted:#a7bac8;--red:#ff879a}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf6fa;font:16px/1.6 system-ui,sans-serif}body:before{content:"";position:fixed;inset:0;z-index:-1;background:linear-gradient(transparent 97%,#1c354633 98%),linear-gradient(90deg,transparent 97%,#1c354633 98%),radial-gradient(ellipse at 80% 10%,#0d605333,transparent 60%);background-size:46px 46px,46px 46px,100% 100%}.rain{position:fixed;top:0;right:2%;color:#53ffc617;font:18px/2 monospace;writing-mode:vertical-rl;letter-spacing:8px;z-index:-1;animation:drift 28s linear infinite;pointer-events:none}@keyframes drift{from{transform:translateY(-120px)}to{transform:translateY(100px)}}@media(prefers-reduced-motion:reduce){.rain{animation:none}}.wrap{max-width:1120px;margin:auto;padding:30px 24px}header{display:flex;justify-content:space-between;align-items:center;padding-bottom:26px;border-bottom:1px solid var(--line);gap:20px}.brand{font-size:24px;font-weight:750;letter-spacing:-1px}.brand span{color:var(--green)}.tag,.eyebrow{font:12px monospace;letter-spacing:2px;text-transform:uppercase;color:var(--green)}.tag{padding:7px 12px;border:1px solid #365449;border-radius:4px}.hero{padding:44px 0 26px}.hero h1{font-size:clamp(34px,5vw,57px);letter-spacing:-2px;line-height:1.1;margin:14px 0 20px;max-width:850px}.hero h1 span{color:var(--green)}p{margin:10px 0}.hero p{color:var(--muted);max-width:760px}.scan{padding:26px;border:1px solid #395d55;border-radius:14px;background:#0d1822ed;box-shadow:0 0 45px #37ffc008}.scan label{font-weight:650;display:block;margin-bottom:12px}.entry{display:flex;gap:12px}input{flex:1;min-width:0;padding:17px;background:#060e16;border:1px solid #3d5363;border-radius:7px;color:#f2fbff;font:16px monospace}input:focus{outline:2px solid var(--green);outline-offset:2px}button{border:0;border-radius:7px;padding:16px 23px;background:var(--green);color:#08221b;font:700 15px system-ui;cursor:pointer}button:hover{background:#adffdc}.privacy{color:var(--muted);font-size:13px;margin-top:13px}.capabilities{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:24px 0}.mini,.result,.explain,.limits{border:1px solid var(--line);border-radius:12px;background:#0b1520ed;padding:22px}.mini b{display:block;color:var(--cyan);font-size:14px}.mini p{font-size:13px;color:var(--muted)}.result{margin-top:25px;border-left:4px solid var(--green)}.result.bad{border-left-color:var(--red)}.result h2{font-size:28px;margin:8px 0;color:var(--green)}.result.bad h2{color:var(--red)}.url{font:14px/1.7 monospace;overflow-wrap:anywhere;color:#cfe5ef}.pill{display:inline-block;border:1px solid var(--line);padding:5px 10px;font-size:12px;border-radius:4px;margin:8px 8px 4px 0}.action{margin-top:18px;border-top:1px solid var(--line);padding-top:16px;color:#e7f6ef}.explain{margin-top:18px}.explain h3{font-size:20px;margin:0 0 15px}.checks{display:grid;grid-template-columns:1fr 1fr;gap:12px}.check{padding:16px;border:1px solid var(--line);border-radius:7px;border-top:2px solid #536e7e}.check.good{border-top-color:var(--green)}.check.bad{border-top-color:var(--red)}.check.warn{border-top-color:#e4c36a}.check b{font-size:14px}.check p{font-size:13px;color:var(--muted);overflow-wrap:anywhere}.limits{margin-top:22px;font-size:13px;color:var(--muted)}.limits b{color:var(--cyan)}details{margin-top:20px}summary{cursor:pointer;color:var(--cyan);font-size:14px}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font:13px/1.8 monospace;margin-top:16px}td{border-bottom:1px solid var(--line);padding:7px 10px;overflow-wrap:anywhere}td:last-child{text-align:right;color:var(--green)}footer{display:flex;justify-content:space-between;gap:12px;border-top:1px solid var(--line);margin-top:30px;padding:20px 0;color:var(--muted);font:12px monospace}.error{padding:16px;border:1px solid var(--red);color:var(--red);margin-top:20px;overflow-wrap:anywhere}@media(max-width:650px){.wrap{padding:20px 15px}.tag{display:none}.hero{padding-top:28px}.entry{flex-direction:column}.scan{padding:19px}.capabilities,.checks{grid-template-columns:1fr}.mini{padding:15px}.hero h1{letter-spacing:-1px}footer{flex-direction:column}}
</style></head><body><div class="rain" aria-hidden="true">01001011 01000101 00110001 01001011 01000101 00110001 01001011 01000101</div><div class="wrap"><header><div class="brand">◈ PhishGuard <span>AI</span></div><div class="tag">URL threat intelligence</div></header><main><section class="hero"><div class="eyebrow">Inspect the link. Understand the risk.</div><h1>Spot the disguise.<br><span>Before you click.</span></h1><p>AI-powered URL analysis with Kenyan brand checks and clear, evidence-based explanations. Scan a link without visiting the destination.</p></section><section class="scan"><form action="/check" method="post"><label for="url">URL to analyse</label><div class="entry"><input id="url" name="url" type="text" required maxlength="2048" autocomplete="off" spellcheck="false" placeholder="Paste the full website address" value="{{ url }}"><button type="submit">Analyse URL →</button></div></form><p class="privacy">URL-text analysis only · No destination browsing · No scan history stored by this app</p></section>{% if error %}<div class="error" role="alert">{{ error }}</div>{% endif %}{% if result %}<section class="result {{ 'bad' if result.label else '' }}" aria-live="polite"><div class="eyebrow">Analysis complete</div><h2>{{ '⚠ Suspicious — likely phishing' if result.label else '✓ Looks legitimate' }}</h2><p class="url">{{ result.url }}</p><div><span class="pill">Decision: {{ result.decided_by }}</span><span class="pill">Model: {{ result.model }}</span>{% if result.brand %}<span class="pill">Brand: {{ result.brand }}</span>{% endif %}{% if result.decided_by == 'machine learning' %}<span class="pill">Model probability: {{ result.model_probability }}%</span>{% else %}<span class="pill">Rule-based verdict · not a probability</span>{% endif %}</div><ul>{% for reason in result.reasons %}<li>{{ reason }}</li>{% endfor %}</ul><p class="action"><b>Recommended next step</b><br>{{ result.action }}</p></section><section class="explain"><h3>Why this result was reached</h3><div class="checks">{% for c in result.checks %}<article class="check {{ c.state }}"><b>{{ c.title }}</b><p>{{ c.detail }}</p></article>{% endfor %}</div><details><summary>Technical details · 29 extracted URL features</summary><div class="table-scroll"><table><tbody>{% for k,v in result.features.items() %}<tr><td>{{ k }}</td><td>{{ v }}</td></tr>{% endfor %}</tbody></table></div></details></section>{% else %}<section class="capabilities"><article class="mini"><b>01 / DOMAIN IDENTITY</b><p>Compare known official domains and identify spelling imitations.</p></article><article class="mini"><b>02 / URL SIGNALS</b><p>Inspect destination structure, hidden hosts and sensitive-action wording.</p></article><article class="mini"><b>03 / AI + EXPLANATION</b><p>Combine learned patterns with brand rules; see which route decided.</p></article></section>{% endif %}<aside class="limits"><b>Know the limits</b><p>A legitimate-looking URL is not a safety guarantee. This tool does not inspect page content, follow redirects, verify ownership or detect compromises on genuine sites. HTTPS and a government suffix do not prove safety. The brand watchlist is curated knowledge, not learned intelligence. Training combines the inherited URL snapshot with clearly labelled generated Kenyan-focused examples; it is not a verified Kenya-only phishing dataset.</p></aside></main><footer><span>PhishGuard AI · 4th Year Project</span><span>URL analysis / Kenyan context / Explainable decisions</span></footer></div></body></html>'''


def validate_url(raw):
    if not raw or len(raw)>2048 or any(ord(c)<32 for c in raw) or any(c.isspace() for c in raw):
        raise ValueError('Enter one valid website address, with no spaces (maximum 2,048 characters).')
    parsed=urlparse(raw if '://' in raw else 'https://'+raw)
    if parsed.scheme.lower() not in ('http','https') or not parsed.hostname:
        raise ValueError('Only HTTP or HTTPS website addresses are supported.')
    _=parsed.port
    if not ('.' in parsed.hostname or parsed.hostname=='localhost'):
        raise ValueError('Enter a full domain such as a website address ending in .com or .co.ke.')
    return raw


@app.route('/')
def index():
    return render_template_string(PAGE,result=None,url='',error=None)


@app.route('/check',methods=['GET','POST'])
def check():
    url=(request.values.get('url') or '').strip()
    if not url:
        return render_template_string(PAGE,result=None,url='',error=None)
    try:
        validate_url(url)
        result=classify(url)
        return render_template_string(PAGE,result=result,url=url,error=None)
    except ValueError as exc:
        return render_template_string(PAGE,result=None,url=url,error=str(exc)),400
    except Exception:
        app.logger.exception('URL analysis failed')
        return render_template_string(PAGE,result=None,url=url,error='Analysis is temporarily unavailable. Check the deployment files and try again.'),503


@app.route('/health')
def health():
    try:
        b=get_bundle()
        return jsonify(status='ok',model=b['name'],accuracy=round(b['accuracy'],4),f1=round(b['f1'],4),training_rows=b['rows'],dataset=b['source'],brands_watched=len(OFFICIAL),evaluation=b['report'])
    except Exception:
        return jsonify(status='error',detail='Training unavailable; check required dataset files.'),503


@app.route('/api/check',methods=['POST'])
def api_check():
    data=request.get_json(silent=True) or request.form
    if not hasattr(data,'get'):
        return jsonify(error='Provide a JSON object with a URL.'),400
    raw=data.get('url')
    if not isinstance(raw,str):
        return jsonify(error='Please provide a URL as text.'),400
    try:
        return jsonify(classify(validate_url(raw.strip())))
    except ValueError as exc:
        return jsonify(error=str(exc)),400
    except Exception:
        return jsonify(error='Analysis temporarily unavailable.'),503


if __name__=='__main__':
    app.run(host='127.0.0.1',port=int(os.environ.get('PORT',5000)))
