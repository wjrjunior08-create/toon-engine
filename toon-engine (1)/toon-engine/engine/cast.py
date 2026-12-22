"""Elenco ORIGINAL do curta 'e_se_itadori_vida_real'."""
DRAW_KEYS = {'shirt', 'pants', 'hair', 'hair_col', 'hat', 'glasses', 'mustache', 'eye_col', 'eye_glow', 'outfit_style', 'weapon', 'aura_col', 'tie', 'cheek', 'h', 'skin', 'boots', 'hair_style', 'accent', 'bulk'}
CAST = {   # v3: first two are generic demo characters; the rest were used in 'e_se_itadori_vida_real'
    'kairo': dict(name='Kairo', hair_col='f4f4ff', hair_style='spiky', eye_col='ffd24a', eye_glow=0.8, outfit_style='coat', shirt='1d2a4a', pants='15151a', aura_col='c050ff', technique='Abismo Violeta'),
    'ren': dict(name='Ren', hair_col='2a1c18', hair_style='spiky', eye_col='ff3030', eye_glow=0.5, outfit_style='uniform', shirt='7a1f2a', pants='15151a', weapon={'kind': 'sword', 'col': 'e8eef8'}, aura_col='ff3a3a', technique='Corte Carmesim'),
    'voce': dict(name='Você', hair_col='1f6b66', hair_style='spiky', shirt='1a1a22', pants='1a1a22', boots='d02030', outfit_style='hoodie', accent='d02030', aura_col='ff8a30', technique='Clarão Dourado'),
    'padeiro': dict(name='Seu Tonico', hair_col='4a3a2a', shirt='ece8dc', pants='5a4a3a', hat='chef', mustache='4a3322', outfit_style='apron', cheek=0.4),
    'mae': dict(name='Mãe', hair_col='3a2418', hair_style='long', shirt='b5578a', pants='3a3550', boots='3a2a2a'),
    'colosso': dict(name='Colosso', h=2.9, bulk=1.7, skin='dfe5ee', shirt='e9eef5', pants='2a3040', boots='dfe5ee', hat='horns', eye_col='40e8ff', eye_glow=1.0, aura_col='a0f0ff'),
}
def look(key, cast=None, **override):
    d = {k: v for k, v in (cast or CAST)[key].items() if k in DRAW_KEYS}; d.update(override); return d
