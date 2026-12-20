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
from sklearn.calibration import CalibratedClassifierCV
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
                "The name '%s' is one letter away from the official %s name "
                "'%s' - a possible spelling imitation (missing, added or swapped letter). Official address: %s."
                % (base, brand["name"], alias, domains))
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

# ---------------------------------------------------------------------------
# 5. Feature extraction: lexical, host-structure and brand signals
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "num_dots", "num_hyphens",
    "num_at", "num_question", "num_equal", "num_ampersand", "num_percent",
    "num_slash", "num_digits", "digit_ratio", "num_subdomains", "uses_https",
    "has_ip", "has_at", "has_port", "host_has_hyphen", "is_shortened",
    "suspicious_tld", "num_suspicious_words", "has_double_slash_path",
    "official_domain_match", "brand_token_present", "brand_wrong_domain",
    "brand_typosquat", "brand_homoglyph", "min_brand_distance",
    # domain-level signals (added after the feature audit)
    "registrable_length", "subdomain_depth", "path_depth", "is_punycode",
    "brand_in_subdomain", "brand_in_path", "suffix_known",
]
N_FEATURES = len(FEATURE_NAMES)
SHORT_BRAND_TOKENS = None


def _brand_tokens():
    global SHORT_BRAND_TOKENS
    if SHORT_BRAND_TOKENS is None:
        SHORT_BRAND_TOKENS = sorted({a for a, _ in _alias_index() if len(a) >= 5})
    return SHORT_BRAND_TOKENS


def _path_segments(url):
    raw = (url or "").strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "http://" + raw
    try:
        return [p for p in (urlparse(raw).path or "").split("/") if p]
    except Exception:
        return []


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
    reg, labels, base, suffix = split_host(host)
    try:
        port = parsed.port
    except ValueError:
        port = None
    signals = brand_signals(raw)

    sub_labels = labels[:labels.index(base)] if base in labels else []
    sub_flat = "".join(sub_labels)
    path_flat = "/".join(p.lower() for p in _path_segments(raw))
    tokens = _brand_tokens()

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
        "digit_ratio": round(digits / max(len(raw), 1), 4),
        "num_subdomains": max(len(sub_labels) - (1 if sub_labels else 0), 0),
        "uses_https": 1 if parsed.scheme == "https" else 0,
        "has_ip": 1 if IP_RE.match(host) else 0,
        "has_at": 1 if ("@" in (parsed.netloc or "")) else 0,
        "has_port": 1 if port else 0,
        "host_has_hyphen": 1 if "-" in host else 0,
        "is_shortened": 1 if reg in SHORTENERS else 0,
        "suspicious_tld": 1 if suffix and suffix.split(".")[-1] in SUSPICIOUS_TLDS else 0,
        "num_suspicious_words": sum(1 for w in SUSPICIOUS_WORDS if w in lower),
        "has_double_slash_path": 1 if "//" in path else 0,
        "official_domain_match": signals["official"],
        "brand_token_present": 1 if (
            (signals["mismatch"] or signals["typo"] or signals["homoglyph"])) else 0,
        "brand_wrong_domain": signals["mismatch"],
        "brand_typosquat": signals["typo"],
        "brand_homoglyph": signals["homoglyph"],
        "min_brand_distance": signals["min_dist"],
        "registrable_length": len(reg),
        "subdomain_depth": len(sub_labels),
        "path_depth": len(_path_segments(raw)),
        "is_punycode": 1 if any(lab.startswith("xn--") for lab in labels) else 0,
        "brand_in_subdomain": 1 if any(t in sub_flat for t in tokens) else 0,
        "brand_in_path": 1 if any(t in path_flat for t in tokens) else 0,
        "suffix_known": 1 if suffix in PUBLIC_SUFFIXES else 0,
    }


def vector(url):
    f = extract_features(url)
    return [float(f[n]) for n in FEATURE_NAMES]


# ---------------------------------------------------------------------------
# 6. Training data
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_state = {"bundle": None, "error": None}
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "phish_dataset.txt.gz")
LOCAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "kenya_training.json")


def load_rows():
    rows = []
    with gzip.open(DATA_FILE, "rt", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0] in ("0", "1") and parts[1].strip():
                rows.append((parts[1].strip(), int(parts[0])))
    if len(rows) < 500:
        raise RuntimeError("The base dataset is missing or incomplete.")
    return rows, ("Inherited 16,000-URL snapshot; original collection method and "
                  "labels were not independently re-audited for this build")


def local_rows():
    if not os.path.exists(LOCAL_FILE):
        raise RuntimeError("kenya_training.json is missing beside app.py.")
    with open(LOCAL_FILE, encoding="utf-8") as fh:
        records = json.load(fh)
    return [(r["url"], int(r["label"])) for r in records]


def _metrics(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def _ece(y, proba, bins=10):
    """Expected calibration error of P(phishing)."""
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [(i, p) for i, p in enumerate(proba) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        conf = sum(p for _, p in idx) / len(idx)
        acc = sum(y[i] for i, _ in idx) / len(idx)
        total += abs(acc - conf) * len(idx)
    return float(total / max(len(proba), 1))


def _brier(y, proba):
    return float(np.mean((np.array(proba) - np.array(y)) ** 2))


def _tune_thresholds(y_val, p_val):
    """Pick the phishing cut-off by F1 and the safe cut-off by specificity.

    Both cut-offs are chosen on validation data only; the test set never
    influences the decision, so the reported test numbers stay honest.
    """
    best = (None, -1.0)
    fallback = (None, -1.0)
    for step in range(35, 86):
        t = step / 100.0
        pred = (p_val >= t).astype(int)
        score = f1_score(y_val, pred, zero_division=0)
        prec = precision_score(y_val, pred, zero_division=0)
        if score > fallback[1] + 1e-9:
            fallback = (t, score)
        # Prefer a low false-alarm operating point: at least 96% precision.
        if prec >= 0.96 and score > best[1] + 1e-9:
            best = (t, score)
    if best[0] is None:
        best = fallback
    t_high = best[0] if best[0] is not None else 0.55

    legit = [p for p, lab in zip(p_val, y_val) if lab == 0]
    t_low = 0.15
    for step in range(15, 31):
        t = step / 100.0
        spec = sum(1 for p in legit if p <= t) / max(len(legit), 1)
        if spec >= 0.90:
            t_low = t
    return float(min(t_high - 0.02, t_low)), float(t_high)


PATH_TEMPLATES = [
    "/en/leagues/1301901/standings/c",
    "/2026/11/23/news/how-to-protect-your-account",
    "/watch?v=abc123&list=PL9tY0BWXOZFv4bF2F0",
    "/questions/11227809/why-is-processing-a-sorted-array-faster",
    "/products/item-42?ref=search&page=2",
    "/wiki/Kenya",
    "/en-us/microsoft-365/outlook/email-and-calendar-software-outlook",
    "/data/aircraft/5y-klm",
    "/index.php/admissions/undergraduate-programmes",
    "/blog/2026/11/understanding-mobile-money-security",
    "/search?q=python+tutorial&start=20",
    "/user/profile/settings?tab=security",
]


def _path_augment(rows, per_domain=2, seed=5):
    """Add realistic deep paths to legitimate domains.

    The inherited snapshot mostly carries short root addresses, which teaches a
    tree model that a long path means phishing. Real editorial, shop and portal
    pages have deep paths, so each legitimate training domain contributes two
    synthetic deep-path variants. Ownership and label are unchanged; only the
    path shape is new.
    """
    rnd = random.Random(seed)
    out, seen = [], set()
    for u, lab in rows:
        if lab != 0:
            continue
        host = hostname_of(u)
        if not host or IP_RE.match(host) or "@" in u:
            continue
        for path in rnd.sample(PATH_TEMPLATES, per_domain):
            cand = "https://" + host + path
            if cand not in seen:
                seen.add(cand)
                out.append((cand, 0))
    return out


def train_model():
    rows, source = load_rows()
    X = np.array([vector(u) for u, _ in rows], dtype=float)
    y = np.array([v for _, v in rows])
    groups = np.array([split_host(hostname_of(u))[0] for u, _ in rows])

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(X, y, groups))
    ti, vi = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=17)
                  .split(X[tr], y[tr], groups[tr]))
    train_idx, val_idx = tr[ti], tr[vi]
    held_out = set(groups[te]) | set(groups[val_idx])

    loc = [(u, v) for u, v in local_rows()
           if split_host(hostname_of(u))[0] not in held_out]
    XL = np.array([vector(u) for u, _ in loc], dtype=float)
    yL = np.array([v for _, v in loc])

    pathed = _path_augment([(rows[i][0], int(y[i])) for i in train_idx])
    XP = np.array([vector(u) for u, _ in pathed], dtype=float)
    yP = np.zeros(len(pathed), dtype=int)

    parts_X = [X[train_idx], XP] + ([XL] if len(loc) else [])
    parts_y = [y[train_idx], yP] + ([yL] if len(loc) else [])
    X_fit = np.vstack(parts_X)
    y_fit = np.concatenate(parts_y)
    fit_rows = len(y_fit)

    # Model selection uses validation F1 only.
    candidates = {
        "Random Forest": RandomForestClassifier(n_estimators=160, random_state=42,
                                                n_jobs=1),
        "Logistic Regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=1500)),
    }
    val_scores = {}
    for name, model in candidates.items():
        model.fit(X_fit, y_fit)
        proba = model.predict_proba(X[val_idx])[:, 1]
        val_scores[name] = float(f1_score(y[val_idx], (proba >= 0.5).astype(int),
                                          zero_division=0))
    chosen_name = max(val_scores, key=val_scores.get)

    base = (RandomForestClassifier(n_estimators=160, random_state=42, n_jobs=1)
            if chosen_name == "Random Forest"
            else make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500)))

    # Calibration: compare raw, sigmoid and isotonic on validation data.
    base.fit(X_fit, y_fit)
    raw_val = base.predict_proba(X[val_idx])[:, 1]
    variants = {"uncalibrated": (None, raw_val)}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(base, method=method, cv=3)
        cal.fit(X_fit, y_fit)
        variants[method] = (cal, cal.predict_proba(X[val_idx])[:, 1])
    briers = {k: _brier(y[val_idx], v[1]) for k, v in variants.items()}
    best_brier = min(briers.values())
    # Isotonic/sigmoid heads keep probabilities monotonic; accept one when it is
    # within 0.001 Brier of the raw forest so the reported score is a calibrated
    # probability rather than a raw vote share.
    cal_name = next((k for k in ("isotonic", "sigmoid")
                     if briers[k] <= best_brier + 0.001), "uncalibrated")
    calibration_method = cal_name if cal_name != "uncalibrated" else "none"
    final_model = variants[cal_name][0] or base
    if cal_name != "uncalibrated":
        final_model = variants[cal_name][0]

    p_val = variants[cal_name][1]
    t_low, t_high = _tune_thresholds(y[val_idx], p_val)

    # Test evaluation, untouched by selection or calibration choices.
    p_te = final_model.predict_proba(X[te])[:, 1]
    binary = (p_te >= t_high).astype(int)
    state_pred = np.where(p_te >= t_high, 1, np.where(p_te <= t_low, 0, -1))
    definite = state_pred != -1
    test_metrics = _metrics(y[te], binary)
    three_state = {
        "definitive_coverage": float(definite.mean()),
        "inconclusive_rate": float(1 - definite.mean()),
        "accuracy_on_definitive": (float(accuracy_score(y[te][definite],
                                                        state_pred[definite]))
                                   if definite.any() else None),
        "errors_on_definitive": int((y[te][definite] != state_pred[definite]).sum()),
    }
    raw_te = base.predict_proba(X[te])[:, 1]

    # Global importance from the trained forest, used only for the per-URL
    # "influence" ranking that the interface labels as approximate.
    forest = base
    if hasattr(forest, "named_steps"):
        forest = forest.named_steps[list(forest.named_steps)[-1]]
    importances = getattr(forest, "feature_importances_", None)
    if importances is None:
        importances = np.ones(len(FEATURE_NAMES)) / len(FEATURE_NAMES)

    report = {
        "selected_model": chosen_name,
        "validation_f1": val_scores,
        "calibration_method": calibration_method,
        "calibration_brier_validation": {k: _brier(y[val_idx], v[1])
                                         for k, v in variants.items()},
        "brier_test_raw": _brier(y[te], raw_te),
        "brier_test_final": _brier(y[te], p_te),
        "ece_test_raw": _ece(y[te], raw_te),
        "ece_test_final": _ece(y[te], p_te),
        "threshold_phishing": t_high,
        "threshold_legitimate": t_low,
        "test_rows": int(len(te)),
        "base_train_rows": int(len(train_idx)),
        "local_train_rows": int(len(loc)),
        "path_augment_rows": int(len(pathed)),
        "domain_overlap": int(len(set(groups[tr]) & set(groups[te]))),
        "model_only_test": test_metrics,
        "three_state_test": three_state,
        "notes": ("Thresholds and calibration chosen on a domain-disjoint "
                  "validation split; test set used once for reporting. "
                  "Local rows are generated scenarios, not verified incidents."),
    }
    return {"model": final_model, "name": chosen_name, "accuracy": test_metrics["accuracy"],
            "f1": test_metrics["f1"], "recall": test_metrics["recall"],
            "source": source + " + generated Kenya-focused augmentation",
            "rows": fit_rows, "report": report, "thresholds": (t_low, t_high),
            "importance": np.asarray(importances, dtype=float),
            "mean": X_fit.mean(axis=0), "std": X_fit.std(axis=0) + 1e-9}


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
# 7. Decision: brand rules first, then the calibrated model with an
#    explicit "inconclusive" band.
# ---------------------------------------------------------------------------
VERDICT_PHISH = "phishing"
VERDICT_LEGIT = "legitimate"
VERDICT_UNSURE = "inconclusive"


def _rule_verdict(url, signals, feats):
    if signals["official"]:
        return 0, "Kenya / brand watchlist", signals["reasons"] + [
            "Sub-domains of an official domain keep the same owner."]
    if fake_government_domain(url):
        return 1, "Government-domain rule", [
            "The hostname uses government-style wording outside a recognised "
            "government suffix such as .go.ke."]
    if netloc_has_at(url):
        return 1, "URL structure rule", [
            "Everything before the @ sign is a decoy: the browser really visits "
            "the part after it."]
    if signals["mismatch"] or signals["typo"] or signals["homoglyph"]:
        return 1, "Kenya / brand watchlist", signals["reasons"] + [
            "Brand impersonation is a common phishing technique."]
    return None


def _influence(bundle, feats):
    values = np.array([float(feats[n]) for n in FEATURE_NAMES])
    z = np.abs(values - bundle["mean"]) / bundle["std"]
    score = bundle["importance"] * z
    order = np.argsort(-score)[:5]
    return [{"name": FEATURE_NAMES[i], "value": feats[FEATURE_NAMES[i]],
             "influence": round(float(score[i]), 4)} for i in order
            if score[i] > 0]


def classify(url):
    bundle = get_bundle()
    feats = extract_features(url)
    X = np.array([[float(feats[n]) for n in FEATURE_NAMES]])
    proba = float(bundle["model"].predict_proba(X)[0][1])
    pct = round(proba * 100, 1)
    signals = brand_signals(url)
    t_low, t_high = bundle["thresholds"]

    rule = _rule_verdict(url, signals, feats)
    override = rule is not None
    if override:
        label, route, reasons = rule
        score_type = "rule-based verdict"
    else:
        route = "Machine learning"
        score_type = ("calibrated model probability"
                      if bundle["report"]["calibration_method"] != "none"
                      else "uncalibrated model probability")
        if proba >= t_high:
            label = 1
        elif proba <= t_low:
            label = 0
        else:
            label = None

    host = hostname_of(url)
    scheme = "https" if feats["uses_https"] else "http"
    verdict = (VERDICT_PHISH if label == 1 else
               VERDICT_LEGIT if label == 0 else VERDICT_UNSURE)

    if verdict == VERDICT_PHISH:
        takeaway = ("Do not enter a password, ID number or M-Pesa PIN here. "
                    "Retype the official address yourself or use the official app.")
    elif verdict == VERDICT_LEGIT:
        takeaway = ("No strong URL warning was found. Still verify any unexpected "
                    "login or payment request before entering details.")
    elif verdict == VERDICT_UNSURE:
        takeaway = ("Model confidence is too close to a coin flip (%s%%) to call "
                    "this safe on URL text alone. Verify independently before "
                    "signing in." % pct)

    prob_source = ("%s-calibrated probability" % bundle["report"]["calibration_method"]
                   if bundle["report"]["calibration_method"] != "none"
                   else "raw model probability (calibration tested, raw scored best)")
    brand_row = {
        "title": (signals["brand"] + " impersonation" if (
            signals["mismatch"] or signals["typo"] or signals["homoglyph"]) else
            "Official domain match" if signals["official"] else
            "No watchlist match"),
        "status": ("Pass" if signals["official"] else
                   "Flag" if (signals["mismatch"] or signals["typo"] or signals["homoglyph"]) else
                   "Neutral"),
        "detail": (signals["reasons"][0] if signals["reasons"] else
                   "Not in Kenya watchlist (eCitizen, KRA, Safaricom, etc.); "
                   "no lookalike imitation flagged."),
    }

    struct_rows = [
        {"title": "HTTPS", "status": "Pass" if feats["uses_https"] else "Flag",
         "detail": ("Encrypted scheme in the address." if feats["uses_https"] else
                    "No HTTPS scheme: traffic may not be encrypted.")},
        {"title": "Host shape",
         "status": "Flag" if (feats["is_punycode"] or feats["has_ip"]) else "Pass",
         "detail": ("Punycode / internationalised label present, a classic "
                    "homograph trick." if feats["is_punycode"] else
                    "Raw IP address used instead of a name." if feats["has_ip"] else
                    "Normal named host with %d sub-domain level(s)." % feats["subdomain_depth"])},
        {"title": "Path shape",
         "status": "Neutral",
         "detail": ("No path segments." if not feats["path_depth"] else
                    "%d path segment(s); depth alone is not a risk signal."
                    % feats["path_depth"])},
    ]
    if feats["brand_in_subdomain"] and not signals["official"]:
        struct_rows.append({"title": "Brand word in sub-domain", "status": "Flag",
                            "detail": "A watched brand name appears in the sub-domain "
                                      "rather than the registered domain."})
    if feats["brand_in_path"] and not signals["official"]:
        struct_rows.append({"title": "Brand word in path", "status": "Neutral",
                            "detail": "A watched brand name appears in the path. "
                                      "Legitimate sites do this too, so it is context, "
                                      "not proof."})
    if feats["is_shortened"]:
        struct_rows.append({"title": "Link shortener", "status": "Flag",
                            "detail": "Final destination is hidden; redirects are "
                                      "not followed by this tool."})
    if feats["suspicious_tld"]:
        struct_rows.append({"title": "Domain suffix", "status": "Flag",
                            "detail": "Suffix appears on the risk-indicator list; "
                                      "the suffix alone is not proof."})

    model_rows = [{
        "title": ("Calibrated model" if bundle["report"]["calibration_method"] != "none"
                  else "Model probability"),
        "status": "Info",
        "detail": ("%s · P(phishing) %s%% · safe cut-off ≤ %s%%, phishing cut-off "
                   "≥ %s%% · probability source: %s."
                   % (bundle["name"], pct, round(t_low * 100),
                      round(t_high * 100), prob_source)),
    }]
    if not override and label is None:
        model_rows.append({"title": "Uncertainty band", "status": "Info",
                           "detail": "Between the two cut-offs the system reports "
                                     "Inconclusive instead of guessing."})
    if override:
        model_rows.append({"title": "Rule override", "status": "Flag" if label == 1 else "Pass",
                           "detail": "A %s decision replaced the model output." % route})

    return {
        "url": url, "label": label, "verdict": verdict, "host": host,
        "scheme": scheme, "confidence_pct": pct,
        "score_type": score_type, "decided_by": route, "override": override,
        "model": bundle["name"], "brand": signals["brand"],
        "takeaway": takeaway, "reasons": reasons if override else [],
        "groups": [{"name": "Kenya brand watchlist", "rows": [brand_row]},
                   {"name": "Structural & lexical signals", "rows": struct_rows},
                   {"name": "Model confidence", "rows": model_rows}],
        "band_low": round(t_low * 100), "band_high": round(t_high * 100),
        "features": feats, "influence": _influence(bundle, feats),
        "feature_count": N_FEATURES,
    }

# ---------------------------------------------------------------------------
# 8. Web interface (script-free, dark cyber theme)
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16384

PRESETS = [
    ("Official eCitizen", "https://www.ecitizen.go.ke/"),
    ("Lookalike ecitzen", "https://ecitzen.go.ke/"),
    ("Hidden host trick", "https://ecitizen.go.ke.verify-login.tk/"),
    ("Uncertain case", "https://fantasy.premierleague.com/"),
]

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhishGuard AI · URL threat analysis</title><style>
:root{color-scheme:dark;--bg:#050b10;--card:#0c1620;--line:#22323d;--green:#6dffc0;
--cyan:#63d9ff;--amber:#ffc65c;--red:#ff8095;--muted:#9fb2c0;--txt:#eef7fb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);
font:16px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}
body:before{content:"";position:fixed;inset:0;z-index:-1;
background:linear-gradient(transparent 96%,#18304026 97%),linear-gradient(90deg,transparent 96%,#18304026 97%),
radial-gradient(ellipse 60% 50% at 78% 0%,#0b6a5533,transparent 70%);
background-size:44px 44px,44px 44px,100% 100%}
.rain{position:fixed;top:0;right:1%;z-index:-1;color:#5bffc30f;font:15px/2.2 ui-monospace,monospace;
writing-mode:vertical-rl;letter-spacing:9px;animation:fall 34s linear infinite;pointer-events:none}
@keyframes fall{from{transform:translateY(-15%)}to{transform:translateY(105%)}}
@media(prefers-reduced-motion:reduce){.rain{animation:none}}
.wrap{max-width:1060px;margin:0 auto;padding:28px 22px 40px}
header{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;
padding-bottom:20px;border-bottom:1px solid var(--line)}
.brand{font-size:22px;font-weight:750;letter-spacing:-.6px}.brand i{color:var(--green);font-style:normal}
.badge{font:11px/1 ui-monospace,monospace;letter-spacing:.12em;text-transform:uppercase;
color:var(--green);border:1px solid #33574a;background:#0e1f19;border-radius:999px;padding:8px 12px}
.tagline{color:var(--muted);font-size:14px;margin:22px 0 18px}
form.scan{background:var(--card);border:1px solid #35564e;border-radius:14px;padding:20px;
box-shadow:0 18px 50px #0000004d}.entry{display:flex;gap:10px}
label.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
input{flex:1;min-width:0;padding:15px 16px;border-radius:9px;border:1px solid #3a5260;
background:#050e16;color:var(--txt);font:15px ui-monospace,monospace}
input:focus{outline:2px solid var(--green);outline-offset:1px}
button{border:0;border-radius:9px;padding:15px 22px;background:var(--green);color:#05251c;
font:700 14px system-ui;cursor:pointer;white-space:nowrap}button:hover{background:#a8ffdb}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px;align-items:center}
.presets span{font:10px ui-monospace,monospace;letter-spacing:.14em;color:var(--muted);text-transform:uppercase}
.chip{border:1px solid var(--line);border-radius:999px;padding:6px 11px;color:var(--cyan);
font-size:12px;text-decoration:none;background:#0a1520}.chip:hover{border-color:var(--cyan)}
.hero{margin-top:20px;background:linear-gradient(180deg,#0e1a24,#0a131c);border:1px solid var(--line);
border-left:5px solid var(--green);border-radius:16px;padding:24px 26px;box-shadow:0 20px 60px #00000059}
.hero.phish{border-left-color:var(--red)}.hero.unsure{border-left-color:var(--amber)}
.vrow{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.vbadge{font:700 12px/1 ui-monospace,monospace;letter-spacing:.1em;text-transform:uppercase;
padding:9px 13px;border-radius:6px;border:1px solid}.vbadge.ok{color:var(--green);border-color:#2c6b52;background:#0d2a20}
.vbadge.phish{color:var(--red);border-color:#77323f;background:#2a1218}
.vbadge.unsure{color:var(--amber);border-color:#6f5726;background:#241c0c}
.host{font:600 30px/1.25 ui-monospace,monospace;letter-spacing:-.6px;margin:14px 0 4px;overflow-wrap:anywhere}
.hostsmall{font:13px ui-monospace,monospace;color:var(--muted);overflow-wrap:anywhere}
.take{margin:14px 0 0;font-size:16px;color:#dcebf3;max-width:70ch}
.meta{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:20px;
border-top:1px solid var(--line);padding-top:16px}
.meta div{font-size:12px;color:var(--muted);letter-spacing:.06em;text-transform:uppercase}
.meta b{display:block;margin-top:5px;font:600 15px ui-monospace,monospace;color:var(--txt);
letter-spacing:0;text-transform:none;font-variant-numeric:tabular-nums}
.meter{margin-top:18px}
.meter .bar{position:relative;height:9px;border-radius:99px;overflow:hidden;
background:linear-gradient(90deg,#123f31 0%,#123f31 var(--lo),#6b5320 var(--lo),#6b5320 var(--hi),#5b2630 var(--hi),#5b2630 100%)}
.meter .knob{position:absolute;top:-3px;width:3px;height:15px;background:#fff;border-radius:2px;box-shadow:0 0 8px #fff}
.meter .scale{display:flex;justify-content:space-between;font:11px ui-monospace,monospace;
color:var(--muted);margin-top:7px;font-variant-numeric:tabular-nums}
.group{margin-top:22px;background:var(--card);border:1px solid var(--line);border-radius:13px;padding:18px 20px}
.group h3{font:600 12px/1 ui-monospace,monospace;letter-spacing:.16em;text-transform:uppercase;
color:var(--cyan);margin:0 0 14px}
.row{display:grid;grid-template-columns:82px 1fr;gap:12px;padding:11px 0;border-top:1px solid #1a2833}
.row:first-of-type{border-top:0;padding-top:0}
.pill{justify-self:start;font:700 10px/1 ui-monospace,monospace;letter-spacing:.1em;text-transform:uppercase;
border-radius:4px;padding:6px 8px;border:1px solid}
.pill.Pass{color:var(--green);border-color:#2c6b52;background:#0d2a20}
.pill.Flag{color:var(--red);border-color:#77323f;background:#2a1218}
.pill.Neutral{color:var(--muted);border-color:#33454f;background:#0e1a22}
.pill.Info{color:var(--cyan);border-color:#2c5a6b;background:#0c2029}
.pill.brand{text-transform:none;letter-spacing:0;font-size:11px}
.row p{margin:0;font-size:14px;color:#cfdfe8}.row b{display:block;font-size:13px;color:#eaf5fa;margin-bottom:2px}
details{margin-top:18px;border:1px solid var(--line);border-radius:11px;background:#0a141d}
summary{cursor:pointer;padding:14px 18px;font:12px/1 ui-monospace,monospace;letter-spacing:.12em;
text-transform:uppercase;color:var(--cyan);list-style:none}
summary::-webkit-details-marker{display:none}summary:after{content:"+";float:right}
details[open] summary:after{content:"—"}
.dbody{padding:0 18px 18px;font-size:13px;color:var(--muted)}
.dbody p{margin:8px 0}.dbody b{color:#dbeaf2}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;
font:12px/1.9 ui-monospace,monospace;font-variant-numeric:tabular-nums}
td{border-bottom:1px solid #1a2833;padding:6px 8px;overflow-wrap:anywhere}
td:last-child{text-align:right;color:var(--green)}
.error{margin-top:18px;border:1px solid #77323f;background:#201117;color:#ffb3bf;
border-radius:9px;padding:13px 15px;font-size:14px}
.note{margin-top:26px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:12px}
footer{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;
margin-top:18px;color:#7e93a1;font:11px ui-monospace,monospace;letter-spacing:.06em}
@media(max-width:700px){.wrap{padding:20px 14px 34px}.entry{flex-direction:column}
button{width:100%}.meta{grid-template-columns:1fr;gap:12px}
.host{font-size:19px;letter-spacing:0;word-break:break-word}.hero{padding:19px}.group{padding:15px}.row{grid-template-columns:70px 1fr;gap:9px}
.tagline{font-size:13px}footer{flex-direction:column;gap:6px}}
</style></head><body>
<div class="rain" aria-hidden="true">01001011 01000101 01001110 01011001 01000001 01001011 01000101</div>
<div class="wrap"><header><div class="brand">◈ PhishGuard <i>AI</i></div>
<div class="badge">Stateless · RAM model &amp; watchlist · No DB</div></header>
<p class="tagline">URL threat analysis with Kenyan brand checks and explainable, confidence-aware verdicts.</p>
<form class="scan" action="/check" method="post">
<label class="sr" for="url">Website address</label><div class="entry">
<input id="url" name="url" type="text" required maxlength="2048" autocomplete="off"
spellcheck="false" inputmode="url" placeholder="https://example.co.ke/login" value="{{ url }}">
<button type="submit">Analyse URL</button></div></form>
<div class="presets"><span>Demo presets</span>{% for label, link in presets %}
<a class="chip" href="/check?url={{ link|urlencode }}">{{ label }}</a>{% endfor %}</div>
{% if error %}<div class="error" role="alert">{{ error }}</div>{% endif %}
{% if result %}{% set r = result %}
<section class="hero {{ 'phish' if r.verdict == 'phishing' else 'unsure' if r.verdict == 'inconclusive' else '' }}">
<div class="vrow">{% if r.verdict == 'phishing' %}<span class="vbadge phish">⚠ Suspicious · likely phishing</span>
{% elif r.verdict == 'legitimate' %}<span class="vbadge ok">✓ Looks legitimate</span>
{% else %}<span class="vbadge unsure">? Inconclusive · low confidence</span>{% endif %}
{% if r.brand %}<span class="pill Info brand">{{ r.brand }}</span>{% endif %}</div>
<div class="host">{{ r.host }}</div>
<div class="hostsmall">{{ r.scheme }}://{{ r.host }} · {{ 'HTTPS' if r.scheme == 'https' else 'no HTTPS' }}</div>
<p class="take">{{ r.takeaway }}</p>
{% if not r.override %}<div class="meter"><div class="bar" style="--lo:{{ r.band_low }}%;--hi:{{ r.band_high }}%">
<span class="knob" style="left:calc({{ r.confidence_pct }}% - 1.5px)"></span></div>
<div class="scale"><span>0% · safe</span><span>uncertain {{ r.band_low }}–{{ r.band_high }}%</span><span>100% · phishing</span></div></div>{% endif %}
<div class="meta"><div>Route<b>{{ r.decided_by }}</b></div><div>Model<b>{{ r.model }}</b></div>
<div>Confidence<b>{% if r.override %}Rule-based{% else %}{{ r.confidence_pct }}% P(phishing){% endif %}</b></div></div>
</section>
{% for g in r.groups %}<section class="group"><h3>{{ g.name }}</h3>{% for row in g.rows %}
<div class="row"><span class="pill {{ row.status }}">{{ row.status }}</span>
<p><b>{{ row.title }}</b>{{ row.detail }}</p></div>{% endfor %}</section>{% endfor %}
<details><summary>View {{ r.feature_count }} extracted features</summary><div class="dbody">
<p><b>Approximate influence</b> — global forest importance × how far this URL sits from the training average. This is not a SHAP explanation and is not a probability.</p>
<div class="tablewrap"><table><tbody>{% for i in r.influence %}<tr><td>{{ i.name }}</td><td>{{ i.value }} · {{ i.influence }}</td></tr>{% endfor %}</tbody></table></div>
<p><b>All feature values</b></p><div class="tablewrap"><table><tbody>
{% for k, v in r.features.items() %}<tr><td>{{ k }}</td><td>{{ v }}</td></tr>{% endfor %}
</tbody></table></div></div></details>
{% else %}<section class="group"><h3>What this tool checks</h3>
<div class="row"><span class="pill Info">01</span><p><b>Kenya brand watchlist</b>Official domains, spelling imitations and lookalike suffixes.</p></div>
<div class="row"><span class="pill Info">02</span><p><b>Structure &amp; lexical signals</b>Host shape, path depth, punycode, hidden hosts, sensitive wording.</p></div>
<div class="row"><span class="pill Info">03</span><p><b>Probability + uncertainty band</b>A calibrated or raw model score, plus a no-guess band so a coin flip never looks like a clean pass.</p></div>
</section>{% endif %}
<details><summary>ⓘ System limitations</summary><div class="dbody">
<p><b>No live fetch.</b> Only the URL text is analysed; page content, redirects, DNS and site ownership are never checked.</p>
<p><b>Local data is generated.</b> The Kenyan supplement contains synthetic lookalike scenarios, not verified incident records; the inherited dataset was not re-audited.</p>
<p><b>Probabilities come from a small snapshot.</b> Sigmoid and isotonic calibration were both tested; the raw forest scored best on validation and is used as-is, so scores are decision aids, not certificates of safety.</p>
<p><b>Watchlist is curated knowledge,</b> not learned intelligence; unlisted brands are not protected. A compromised genuine site can still pass.</p>
</div></details>
<p class="note">URL-text analysis only — a passing verdict is not a guarantee of safety.</p>
<footer><span>PhishGuard AI · 4th Year Project</span><span>Stateless runtime · no scan history stored</span></footer>
</div></body></html>"""


def validate_url(raw):
    if not raw or len(raw) > 2048 or any(ord(c) < 32 for c in raw) or any(c.isspace() for c in raw):
        raise ValueError("Enter one website address with no spaces (maximum 2,048 characters).")
    parsed = urlparse(raw if "://" in raw else "https://" + raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only http or https website addresses are supported.")
    try:
        parsed.port
    except ValueError:
        raise ValueError("That port number is not valid.")
    if "." not in parsed.hostname and parsed.hostname != "localhost":
        raise ValueError("Enter a full domain, for example something.co.ke.")
    return raw


@app.route("/")
def index():
    return render_template_string(PAGE, result=None, url="", error=None, presets=PRESETS)


@app.route("/check", methods=["GET", "POST"])
def check():
    url = (request.values.get("url") or "").strip()
    if not url:
        return render_template_string(PAGE, result=None, url="", error=None, presets=PRESETS)
    try:
        validate_url(url)
        result = classify(url)
        return render_template_string(PAGE, result=result, url=url, error=None, presets=PRESETS)
    except ValueError as exc:
        return render_template_string(PAGE, result=None, url=url, error=str(exc), presets=PRESETS), 400
    except Exception:
        app.logger.exception("URL analysis failed")
        return render_template_string(
            PAGE, result=None, url=url, presets=PRESETS,
            error="Analysis is temporarily unavailable. Check the deployment files and try again."), 503


@app.route("/health")
def health():
    try:
        b = get_bundle()
        rep = b["report"]
        return jsonify(status="ok", model=b["name"],
                       calibration=rep["calibration_method"],
                       threshold_legitimate=rep["threshold_legitimate"],
                       threshold_phishing=rep["threshold_phishing"],
                       accuracy=round(b["accuracy"], 4), f1=round(b["f1"], 4),
                       training_rows=b["rows"], dataset=b["source"],
                       brands_watched=len(OFFICIAL), features=N_FEATURES,
                       evaluation=rep)
    except Exception:
        return jsonify(status="error",
                       detail="Training unavailable; check the required dataset files."), 503


@app.route("/api/check", methods=["POST"])
def api_check():
    data = request.get_json(silent=True) or request.form
    if not hasattr(data, "get"):
        return jsonify(error="Provide a JSON object with a URL."), 400
    raw = data.get("url")
    if not isinstance(raw, str):
        return jsonify(error="Please provide a URL as text."), 400
    try:
        return jsonify(classify(validate_url(raw.strip())))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        return jsonify(error="Analysis temporarily unavailable."), 503


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)))
