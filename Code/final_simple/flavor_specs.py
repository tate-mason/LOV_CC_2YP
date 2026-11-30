"""Flavor specifications and descriptor rules. No empirical I/O."""
import re

SPECIFICATIONS = {
    'three': ['other', 'berry', 'plain'],
    'five': ['other', 'berry', 'plain', 'other_fruits', 'desserts'],
}
PLAIN = r'plain|unflavored'
# Berry blends and berry-flavored desserts belong in berry in the three-group model.
# Short catalog codes are descriptor-only: e.g. ST in generic product text is ambiguous.
BERRY = (r'berr(?:y|ies)|cherr(?:y|ies|i|[ -]jub|\b)|black\s+forest|'
         r'straw[ -]*ber|blue[ -]*ber|black[ -]*ber|rasp[ -]*ber|cran[ -]*ber|'
         r'currants?|'
         r'juneber|serviceber|loganber|mulber|elderber|bilber|boysenber|'
         r'marionber|huckleber|cloudber|lingonber|'
         r'\b(?:strawb|strawbry|strawbrry|strwbry|bluebry|raspbry|cranbry|'
         r'blkbry|blackbry|chrry|cher|cheri)\b')
BERRY_CODES = (r'\b(?:st|stb|strb|strw|strwb|bb|bbp|wbb|blub|blby|rby|rbs|rasp|'
               r'blkby|crby|cran|chjb|mx[ -]?bry|bry|berr|berrs|melonber)\b|'
               r'\b(?:plus|0pct)(?:strb|strawb|mx[ -]?bry|rby)\b|'
               r'\b(?:ic\s+str|ions\s+chch)\b')
PLAIN_CODE = r'\bpln\b'
EXPANDED_BERRY = r'berr(?:y|ies)|straw|blue|rasp|cran'
DESSERT = (r'vanilla|chocolat|\bpie\b|cheesecake|cake|cookie|cookies|brownie|'
           r'pudding|custard|caramel|toffee|butterscotch|fudge|tiramisu|'
           r'cobbler|\btart\b|dessert|sundae|ice\s*cream|creme\s*brulee|'
           r'cr[eè]me\s*br[uû]l[eé]e|dulce|marshmallow|praline|'
           r'cinnamon\s*roll|boston\s*cream|banana\s*cream')
OTHER_FRUIT = (r'cherry|cherries|peach|apricot|nectarine|mango|pineapple|banana|\bapple\b|'
               r'\bpear\b|orange|lemon|lime|citrus|grapefruit|tangerine|'
               r'mandarin|clementine|plum|prune|grape|raisin|fig|date|'
               r'coconut|passion\s*fruit|guava|papaya|kiwi|melon|'
               r'watermelon|cantaloupe|honeydew|pomegranate|lychee|'
               r'tropical|mixed\s*fruit|fruit\s*medley')


def categories(specification='three'):
    try:
        return list(SPECIFICATIONS[specification])
    except KeyError:
        raise ValueError('Unknown flavor specification: '+str(specification)) from None


def classify_descriptor(text, specification='three', product_description=''):
    """Classify a flavor descriptor, with product text as supporting evidence."""
    categories(specification)
    descriptor = str(text or '').lower()
    text = descriptor + ' ' + str(product_description or '').lower()
    if specification == 'three':
        if re.search(BERRY, text) or re.search(BERRY_CODES, descriptor):
            return 'berry'
        if re.search(PLAIN, text) or re.search(PLAIN_CODE, descriptor):
            return 'plain'
        return 'other'
    if re.search(PLAIN, text):
        return 'plain'
    if re.search(DESSERT, text):
        return 'desserts'
    if re.search(EXPANDED_BERRY, text):
        return 'berry'
    if re.search(OTHER_FRUIT, text):
        return 'other_fruits'
    return 'other'


def classification_expression(text, specification='three', product_description=None):
    """Equivalent Polars expression for server-side reference classification."""
    import polars as pl
    categories(specification)
    descriptor = text.fill_null('').str.to_lowercase()
    text = descriptor
    if product_description is not None:
        text = descriptor + pl.lit(' ') + product_description.fill_null('').str.to_lowercase()
    if specification == 'three':
        berry = text.str.contains(BERRY) | descriptor.str.contains(BERRY_CODES)
        plain = text.str.contains(PLAIN) | descriptor.str.contains(PLAIN_CODE)
        return (pl.when(berry).then(pl.lit('berry'))
                .when(plain).then(pl.lit('plain')).otherwise(pl.lit('other')))
    return (pl.when(text.str.contains(PLAIN)).then(pl.lit('plain'))
            .when(text.str.contains(DESSERT)).then(pl.lit('desserts'))
            .when(text.str.contains(EXPANDED_BERRY)).then(pl.lit('berry'))
            .when(text.str.contains(OTHER_FRUIT)).then(pl.lit('other_fruits'))
            .otherwise(pl.lit('other')))
