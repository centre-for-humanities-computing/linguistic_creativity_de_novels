
import pandas as pd


proxy_cols = [

 'wikipedia_word_count_wikipedia_de',
 #'wikipedia_word_count_wikipedia_en',
 'wikipedia_cross_mentions_de',
 #'wikipedia_cross_mentions_en',
 #'wikipedia_has_dedicated_author_page_de',
 #'wikipedia_has_dedicated_author_page_en',
 #'auth_wikipedia_work_mentioned_on_author_page',
 'auth_mention_LA Aachen 2018_readinglist',
 'auth_mention_Aachen 2017/18_readinglist',
 'auth_mention_Augsburg 2020_readinglist',
 'auth_mention_FU Berlin o.J._readinglist',
 'auth_mention_Bochum o.J._readinglist',
 'auth_mention_Braunschweig o.J._readinglist',
 'auth_mention_Dortmund o.J._readinglist',
 'auth_mention_Mannheim o.J._readinglist',
 'auth_mention_Eichstätt-Ingolstadt 2007_readinglist',
 'auth_mention_Frankfurt a.M. o.J._readinglist',
 'auth_mention_Gießen o.J._readinglist',
 'auth_mention_Göttingen o.J._readinglist',
 'auth_mention_Graz 2021_readinglist',
 'auth_mention_Heidelberg 2017_readinglist',
 'auth_mention_Hildesheim o.J._readinglist',
 'auth_mention_Innsbruck o.J._readinglist',
 'auth_mention_Innsbruck 2023_readinglist',
 'auth_mention_Jena 2018_readinglist',
 'auth_mention_Karlsruhe o.J._readinglist',
 'auth_mention_Koblenz o.J._readinglist',
 'auth_mention_Köln o.J._readinglist',
 'auth_mention_Lausanne o.J._readinglist',
 'auth_mention_Leipzig o.J._readinglist',
 'auth_mention_Lüneburg o.J._readinglist',
 'auth_mention_Luxemburg o.J._readinglist',
 'auth_mention_Magdeburg 2020_readinglist',
 'auth_mention_München o.J._readinglist',
 'auth_mention_Oldenburg 2020_readinglist',
 'auth_mention_Osnabrück o.J._readinglist',
 'auth_mention_Passau o.J._readinglist',
 'auth_mention_Potsdam 2022_readinglist',
 'auth_mention_Saarland 2007_readinglist',
 'auth_mention_Salzburg o.J._readinglist',
 'auth_mention_Stuttgart o.J._readinglist',
 'auth_mention_Stuttgart 2022_readinglist',
 'auth_mention_Trier o.J._readinglist',
 'auth_mention_Tübingen o.J._readinglist',
 'auth_mention_Wien o.J._readinglist',
 'auth_mention_Wuppertal 2015_readinglist',
 'auth_mention_Würzburg 2003/04_readinglist',
 'auth_mention_Würzburg 2019_readinglist',
 'auth_mention_Zürich 2013_readinglist',
# "auth_readinglist_percentage",
 #'title_on_readinglist',
 #'title_readinglist_count',
 'auth_mention_willems2014_nameregistry',
 'auth_mention_kremer_kilcher2015_nameregistry',
 'auth_mention_gnüg_möhrmann1999_nameregistry',
 'auth_mention_eke2005_nameregistry',
 'auth_mention_schmitz-emans2009_nameregistry',
 'auth_mention_willems2012a_nameregistry',
 'auth_mention_beutin_et_al2001_nameregistry',
 'auth_mention_willems2015_nameregistry',
 'auth_mention_bunzel2011_nameregistry',
 'auth_mention_fähnders2010_nameregistry',
 'auth_mention_rusterholz2007_nameregistry',
 'auth_mention_alt2011_nameregistry',
 'auth_mention_irsigler_orth2015_nameregistry',
 'auth_mention_willems2012b_nameregistry',
 'auth_mention_willems2012c_nameregistry',
 'auth_mention_buschmeier_kauffmann2010_nameregistry',
 'auth_mention_stoeckmann2011_nameregistry',
 'auth_mention_nusser1991_nameregistry',
 #'auth_mention_aust2000_nameregistry',
 'auth_mention_niefanger2012_nameregistry',
 'auth_mention_dörr2007_nameregistry',
 'auth_mention_baasner2006_nameregistry',
# "auth_registry_percentage",
 #'auth_registry_entry',
 #'auth_registry_count',
 #'title_reclam_current',
 #'title_reclam_marquardt',
 #'title_reclam_any',
 'auth_reclam_current',
 'auth_reclam_marquardt',
 #'auth_reclam_any',

]

READINGLISTS = [c for c in proxy_cols if c.endswith("_readinglist")]
REGISTRIES = [c for c in proxy_cols if c.endswith("_nameregistry")]
UNDECIDED = [c for c in proxy_cols if c not in READINGLISTS + REGISTRIES]   # Wikipedia, Reclam


def compute_shares(df):

    df["readinglist_share"] = df[READINGLISTS].mean(axis=1)
    df["registry_share"] = df[REGISTRIES].mean(axis=1)

    return df


def compute_canon_binaries(df, threshold_lithist = 3, threshold_readinglist=3):

    df = df.copy()

    # SETTINGS
    min_lithis = threshold_lithist             # binary scholarly: in >= 3 literary histories
    min_reading_lists = threshold_readinglist       # binary teaching: on >= 3 reading lists (Reclam current counts as one)
    # binary scholarly, Wikipedia part: at least the mean number of cross mentions (skewed, so the
    # mean is well above the median -- a deliberately strict bar)
    min_cross_mentions = df["wikipedia_cross_mentions_de"].mean()

    SCHOLARLY_RULE = "or"       # "or": histories OR Wikipedia | "and": both required
    # Wikipedia word count: almost every author has a page (word count > 0 for ~97%), so it says
    # little about canonicity on its own and correlates 0.66 with the cross mentions anyway.
    # False = leave it out entirely (default); True = use it in the score AND require
    # word count >= its mean in the Wikipedia part of the binary
    USE_WIKI_WORDCOUNT = False

    # Proxies
    TEACHING_EXTRA = ["auth_reclam_current"]           # 0/1 list, counted as one more reading list
    WIKI_PROXIES = ["wikipedia_cross_mentions_de"] + (["wikipedia_word_count_wikipedia_de"] if USE_WIKI_WORDCOUNT else [])

    # 1) teaching/editions: share of the reading lists + Reclam current (all 0/1, so they combine directly)
    df["teaching_score"] = df[READINGLISTS + TEACHING_EXTRA].mean(axis=1)

    # 2) scholarly/public: literary-history share and Wikipedia are on different scales (share vs.
    #    counts), so each becomes a percentile rank (0-1, only the order counts). Wikipedia is
    #    averaged first, so histories and Wikipedia weigh 50/50 however many Wikipedia proxies are used.
    #    Note: ties get the average rank, so authors with 0 do not get rank 0 (e.g. "in no history"
    #    ~ the middle of the tied block); the order within each proxy is still right.
    r = lambda c: df[c].rank(pct=True)
    wiki_rank = pd.concat([r(c) for c in WIKI_PROXIES], axis=1).mean(axis=1)
    df["scholarly_score"] = (r("registry_share") + wiki_rank) / 2

    # 3) binary targets for the classification

    # for the BINARY targets we want to impose thresholds, ie min 3 registries/reading list scores, min mean crossmentions etc
    n_lithis = df[REGISTRIES].sum(axis=1)
    n_reading_lists = df[READINGLISTS + TEACHING_EXTRA].sum(axis=1)
    hist_ok = n_lithis >= min_lithis
    wiki_ok = df["wikipedia_cross_mentions_de"] >= min_cross_mentions

    if USE_WIKI_WORDCOUNT:
        wiki_ok &= df["wikipedia_word_count_wikipedia_de"] >= df["wikipedia_word_count_wikipedia_de"].mean()


    df["scholarly_canon_binary"] = ((hist_ok | wiki_ok) if SCHOLARLY_RULE == "or"
                                            else (hist_ok & wiki_ok)).astype(int)
    df["teaching_canon_binary"] = (n_reading_lists >= min_reading_lists).astype(int)

    # and an "all" canon binary, positive if both scholarly and teaching criteria are met
    df["all_canon_binary"] = (df["scholarly_canon_binary"]
                                    & df["teaching_canon_binary"]).astype(int)   # positive in both
    
    return df

# ------------------------------------------------------------------
# Single proxy count (no scholarly/educational aggregation)
# ------------------------------------------------------------------
# Three reading lists are near-identical (phi 0.95-0.99, see the factor analysis); they are merged
# into one list (max = author on any of them) so an author on them is not counted three times.
DUPLICATE_LISTS = [
    "auth_mention_FU Berlin o.J._readinglist",
    "auth_mention_München o.J._readinglist",
    "auth_mention_Würzburg 2003/04_readinglist",
]
MERGED_LIST = "auth_mention_FU Berlin+München+Würzburg 2003/04_readinglist"

# Binary proxies that count (Reclam Marquardt is left out: it correlated weakly with everything
# in the factor analysis and was kept separate there)
COUNT_PROXIES = ([c for c in READINGLISTS if c not in DUPLICATE_LISTS] + [MERGED_LIST]
                 + REGISTRIES + ["auth_reclam_current"])


WIKI_BINARIES = ["wiki_cross_binary", "wiki_wordcount_binary"]


def compute_proxy_count(df):
    """Adds `n_proxies`: how many proxies list the author (0/1 proxies + two Wikipedia 0/1 items).
    Each Wikipedia measure (cross mentions, article word count) counts 1 if the author is >= its
    mean over AUTHORS (not texts, so prolific authors do not raise the bar)."""
    df = df.copy()
    df[MERGED_LIST] = df[DUPLICATE_LISTS].fillna(0).max(axis=1)
    authors = df.drop_duplicates("gnd")
    for col, out in [("wikipedia_cross_mentions_de", "wiki_cross_binary"),
                     ("wikipedia_word_count_wikipedia_de", "wiki_wordcount_binary")]:
        df[out] = (df[col] >= authors[col].mean()).astype(int)
    df["n_proxies"] = df[COUNT_PROXIES + WIKI_BINARIES].fillna(0).sum(axis=1)
    return df
