---
name: toon-engine
description: Engine Python/numpy/OpenCV v0.3 para curtas verticais 3D cartoon (cenários z-ordenados, bonecos cápsula com cabelo espetado e movimento secundário, anticipation/hitstop, temas direcionais, sprites RGBA com safe bounds, props, CTA animado, preview obrigatório). Use ao criar um novo vídeo no estilo das sheets.
---
# toon-engine v0.3
Só Python3 + numpy + OpenCV + PIL + scipy + ffmpeg (sem rede/GPU). 1080x1920, 30 fps. ~1-3 s/quadro → render em 2 processos (`render.py a N 2`, escrever em pasta NOVA de frames). Tudo é função pura de `t` (renderização paralela segura).

## Módulos (`engine/`)
- `core.py`: `Cam`, `cam_kf(t,[(t,Cam,'ease')..])`, `cam_mix`, `screen_shake`; transições `whip_blur`, `crossfade`, `dip`; texturas procedurais; `quad`/`box`; luzes; pós `dof`, `bloom`, `grade`, `tonemap`, `vignette`, `grain`.
  - **Fila z-ordenada** `SceneQueue(fr,cam)`: camadas `L_SKY<L_GROUND<L_FAR<L_SIDE<L_SCENE<L_FX`; props+personagens no mesmo `L_SCENE` ordenados por profundidade. `q.char(..., safe=True)` aplica `safe_pos` (x/escala dentro da tela). `apply_fog(fr, **env['fog'])` depois do `flush()`.
  - **Cenários** `env_street(fr,cam,time,q=q)` e `env_arena(fr,cam,q=q)`: céu → chão → skyline/fundo → prédios laterais → seus props/personagens. Sem `q` eles desenham sozinhos.
  - **Temas direcionais** `set_domain_theme('void_glow'|'crimson_rift')` + `apply_theme(img, intensity, t, focus=(x,y))` (sombras tingidas, poça de luz no foco, vinheta centrada no foco, highlights preservados, tonemap; NÃO lava o quadro) e `theme_light(intensity)` → kwargs de rim/tint para `draw_char`.
  - VFX: `hit_flash`, `slash_arc`, `glow_spot`, `light_patch`.
- `char.py`: `draw_char` + `kf(t,[(t,v[,'ease|linear|in|out|back|snap|hold'])...])`, `hand_px`. Novos: `hair_style='spiky'|'long'|'short'`, `sway=(sx,sy)` (inércia do cabelo), `squash` (squash&stretch pelos pés), `bulk` (corpo largo), `accent` (cor do capuz), `outfit_style` casual/uniform/coat/hoodie/apron, `hat` cap/cowboy/chef/horns, `weapon`, `aura_col`, `eye_glow`, `hit_tint`.
- `anim.py`: `anticipate`, `spring`/`sway_from` (movimento secundário sem estado), `impact_squash`, `hitstop(t,hits,frames=3)` (congela 2-4 quadros e recupera sem perder o sync), `env_cue(t,t0,attack,hold,release,lead=)` (luz começa ANTES do cue do áudio), `decay`, `strike_pose`.
- `summon.py`: `draw_summon(fr,cam,pos,h,png,t,appear)` usa PNG RGBA real (`assets/`) se existir; senão colosso articulado (`bulk`) — sempre com safe bounds e altura mínima.
- `props.py`: `shopping_cart` (grade alpha, rodas, alça), `kitchen_sink` (cuba real, torneira, `split`), `crack_decal`, `plate` (espessura, sujeira/brilho), `sponge`, `slipper` (posicionar no `hand_px`).
- `endcards.py`: `cta_frame(t, dur=1.8, protag=...)` CTA animado (pop, coração, botão, cursor, sino, confete). Use 1,5-2 s, nunca hold longo.
- `audio.py` (voice.wav + bgm ducking, envelope, `mux`), `subs.py` (legendas pequenas brancas c/ contorno; `text_over`), `cast.py` (`look(key)`; elenco por vídeo, personagens ORIGINAIS).
- `preview.py`: `auto_times(scenes, fx_peaks, dur)` + `grid(render_frame, times, 'preview.jpg')` com QA (BLOWN-WHITES / TOO-DARK).

## Fluxo v0.3
1. Voz + `words.json`; cues em segundos. 2. Cast + cenários com `SceneQueue` (camadas!). 3. `render_frame(f)`: câmera com `cam_kf`, animação com `kf`/`anticipate`/`hitstop`, secundário com `sway_from`, tema com `env_cue(lead=)`, `theme_light` nos personagens, pós `dof→bloom→grade→apply_theme→vignette`. 4. **Obrigatório: `preview.grid` antes do render completo** (abertura/z-order, cada cena, picos de FX, desfecho) e corrigir o que as flags/olho apontarem. 5. Render 2 processos em pasta nova → `audio.mux`.

## Regras
Contorno marrom grosso, olhos pontuais, membros finos; legendas pequenas (~56px, y=0.80); piso/estrada começam em `cam.z+0.4`; personagens originais (nada copiado de obras existentes); arquivos < 30 MiB (crf 24); conferir caminho do áudio.
Limites: efeitos 2D estilo anime, sem física 3D real; sprites PNG ficam como billboards.
