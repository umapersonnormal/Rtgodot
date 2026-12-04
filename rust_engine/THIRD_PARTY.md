# Licenças de terceiros

O código do `luz` é distribuído sob **MIT OR Apache-2.0** (a licença dupla
padrão do ecossistema Rust). Ele é um *port* do projeto Godot `path_tracing`
deste mesmo repositório; nenhum código-fonte de outros repositórios foi
copiado. Os itens abaixo são algoritmos, constantes ou tabelas de terceiros
usados no código, com a licença verificada de cada um.

## Algoritmos, constantes e tabelas

| Item | Onde | Origem | Licença / situação |
|---|---|---|---|
| Ajuste ACES de Stephen Hill (coeficientes RRT+ODT) | `shaders/display.wgsl` | BakingLab (github.com/TheRealMJP/BakingLab) | MIT — atribuição mantida no shader |
| Números de direção de Sobol (4 dimensões, 32 bits) | `src/renderer/sobol.rs` | S. Joe & F. Y. Kuo, `new-joe-kuo-6.21201` | Licença estilo BSD dos autores (redistribuição permitida com o aviso abaixo) |
| Hash de Owen embaralhado (Laine–Karras / Burley) | `shaders/frame.wgsl` | B. Burley, *Practical Hash-based Owen Scrambling*, JCGT 9(4) 2020 | Algoritmo publicado em artigo; implementação própria |
| Hash PCG | `shaders/frame.wgsl` | M. Jarzynski, M. Olano, JCGT 9(3) 2020 | Algoritmo publicado; implementação própria |
| Base ortonormal | `shaders/math.wgsl` | T. Duff et al., JCGT 6(1) 2017 | Algoritmo publicado; implementação própria |
| GGX VNDF, Smith G2, dielétrico | `shaders/bsdf.wgsl` | Heitz (JCGT 2014/2018), Walter et al. 2007, PBRT-v4 | Algoritmos publicados; implementação própria |
| Deslocamento de raio | `shaders/scene.wgsl` | Wächter & Binder, *Ray Tracing Gems* cap. 6 (2019) | Livro de acesso aberto (CC BY-NC-ND); só o algoritmo foi reimplementado |
| Travessia robusta de AABB | `src/bvh.rs`, `shaders/scene.wgsl` | T. Ize, JCGT 2013 | Algoritmo publicado; implementação própria |
| À-Trous guiado por variância | `shaders/denoise.wgsl` | Dammertz et al. 2010; Schied et al. (SVGF) 2017 | Algoritmos publicados; implementação própria |

Aviso dos números de direção de Sobol:

> Copyright (c) 2008, Frances Y. Kuo and Stephen Joe. All rights reserved.
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions are met:
> redistributions of source code must retain the above copyright notice, this
> list of conditions and the following disclaimer; redistributions in binary
> form must reproduce the above copyright notice, this list of conditions and
> the following disclaimer in the documentation and/or other materials
> provided with the distribution; neither the names of the copyright holders
> nor the names of its contributors may be used to endorse or promote products
> derived from this software without specific prior written permission.
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
> AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.

## Dependências (crates)

Verificadas com `cargo metadata` (Linux x86_64; a lista completa de todas as
plataformas tem 280 pacotes, todos com licenças permissivas). Não há nenhuma
dependência com licença *copyleft* obrigatória: onde aparece LGPL (`r-efi`) ela
é uma das opções de uma licença tripla `MIT OR Apache-2.0 OR LGPL`.

Licenças encontradas: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, Zlib, ISC,
Unlicense, 0BSD, Unicode-3.0, Apache-2.0 WITH LLVM-exception (e, só para as
fontes do menu, OFL-1.1 e Ubuntu-font-1.0). O arquivo
O menu usa [`egui`](https://github.com/emilk/egui) 0.38 (`egui`, `egui-wgpu`,
`egui-winit`: MIT OR Apache-2.0). Ele embute as fontes do `epaint_default_fonts`:
Ubuntu Light ([Ubuntu Font License 1.0](https://ubuntu.com/legal/font-licence)),
Hack e Noto Emoji ([SIL OFL 1.1](https://openfontlicense.org)); as duas
licenças permitem embutir e redistribuir as fontes num programa, e os textos
delas vão junto no pacote do crate. Por isso `OFL-1.1` e `Ubuntu-font-1.0`
também estão na lista abaixo.

`deny.toml` permite exatamente esse conjunto, para verificação automática com
[`cargo-deny`](https://github.com/EmbarkStudios/cargo-deny)
(`cargo deny check licenses`).

| Crate | Versão | Licença |
|---|---|---|
| ab_glyph | 0.2.32 | Apache-2.0 |
| ab_glyph_rasterizer | 0.1.10 | Apache-2.0 |
| adler2 | 2.0.1 | 0BSD OR MIT OR Apache-2.0 |
| ahash | 0.8.15 | MIT OR Apache-2.0 |
| aho-corasick | 1.1.5 | Unlicense OR MIT |
| allocator-api2 | 0.2.22 | MIT OR Apache-2.0 |
| anstream | 1.0.1 | MIT OR Apache-2.0 |
| anstyle | 1.0.15 | MIT OR Apache-2.0 |
| anstyle-parse | 1.0.1 | MIT OR Apache-2.0 |
| anstyle-query | 1.1.6 | MIT OR Apache-2.0 |
| arrayref | 0.3.9 | BSD-2-Clause |
| arrayvec | 0.7.9 | MIT OR Apache-2.0 |
| as-raw-xcb-connection | 1.0.1 | MIT OR Apache-2.0 |
| ash | 0.38.0+1.3.281 | MIT OR Apache-2.0 |
| autocfg | 1.5.1 | Apache-2.0 OR MIT |
| bit-set | 0.10.0 | Apache-2.0 OR MIT |
| bit-vec | 0.9.1 | Apache-2.0 OR MIT |
| bitflags | 2.13.2 | MIT OR Apache-2.0 |
| bytemuck | 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| bytemuck_derive | 1.12.1 | Zlib OR Apache-2.0 OR MIT |
| byteorder-lite | 0.1.0 | Unlicense OR MIT |
| calloop | 0.13.0 | MIT |
| calloop-wayland-source | 0.3.0 | MIT |
| cc | 1.12.0 | MIT OR Apache-2.0 |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 |
| cfg_aliases | 0.2.2 | MIT |
| codespan-reporting | 0.13.1 | Apache-2.0 |
| colorchoice | 1.0.6 | MIT OR Apache-2.0 |
| crc32fast | 1.5.6 | MIT OR Apache-2.0 |
| cursor-icon | 1.2.0 | MIT OR Apache-2.0 OR Zlib |
| dlib | 0.5.3 | MIT |
| document-features | 0.2.12 | MIT OR Apache-2.0 |
| downcast-rs | 1.2.1 | MIT/Apache-2.0 |
| dpi | 0.1.2 | Apache-2.0 AND MIT |
| env_filter | 2.1.0 | MIT OR Apache-2.0 |
| env_logger | 0.11.12 | MIT OR Apache-2.0 |
| equivalent | 1.0.3 | Apache-2.0 OR MIT |
| errno | 0.3.15 | MIT OR Apache-2.0 |
| fdeflate | 0.3.7 | MIT OR Apache-2.0 |
| find-msvc-tools | 0.1.16 | MIT OR Apache-2.0 |
| flate2 | 1.1.11 | MIT OR Apache-2.0 |
| foldhash | 0.2.0 | Zlib |
| gethostname | 1.1.0 | Apache-2.0 |
| getrandom | 0.4.3 | MIT OR Apache-2.0 |
| glam | 0.34.3 | MIT OR Apache-2.0 |
| gpu-allocator | 0.28.0 | MIT OR Apache-2.0 |
| half | 2.7.1 | MIT OR Apache-2.0 |
| hashbrown | 0.16.1 | MIT OR Apache-2.0 |
| hashbrown | 0.17.2 | MIT OR Apache-2.0 |
| image | 0.25.10 | MIT OR Apache-2.0 |
| indexmap | 2.14.2 | Apache-2.0 OR MIT |
| is_terminal_polyfill | 1.70.2 | MIT OR Apache-2.0 |
| jiff | 1.1.0 | Unlicense OR MIT |
| jiff-core | 1.1.0 | Unlicense OR MIT |
| jobserver | 0.1.35 | MIT OR Apache-2.0 |
| libc | 0.2.191 | MIT OR Apache-2.0 |
| libloading | 0.8.9 | ISC |
| libm | 0.2.16 | MIT |
| linux-raw-sys | 0.12.1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| linux-raw-sys | 0.4.15 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| litrs | 1.1.0 | MIT OR Apache-2.0 |
| lock_api | 0.4.14 | MIT OR Apache-2.0 |
| log | 0.4.35 | MIT OR Apache-2.0 |
| memchr | 2.8.3 | Unlicense OR MIT |
| memmap2 | 0.9.12 | MIT OR Apache-2.0 |
| miniz_oxide | 0.8.9 | MIT OR Zlib OR Apache-2.0 |
| miniz_oxide | 0.9.1 | MIT OR Zlib OR Apache-2.0 |
| moxcms | 0.8.1 | BSD-3-Clause OR Apache-2.0 |
| naga | 30.0.2 | MIT OR Apache-2.0 |
| naga-types | 30.0.2 | MIT OR Apache-2.0 |
| num-traits | 0.2.19 | MIT OR Apache-2.0 |
| once_cell | 1.21.4 | MIT OR Apache-2.0 |
| ordered-float | 5.5.1 | MIT |
| owned_ttf_parser | 0.25.1 | Apache-2.0 |
| parking_lot | 0.12.5 | MIT OR Apache-2.0 |
| parking_lot_core | 0.9.12 | MIT OR Apache-2.0 |
| percent-encoding | 2.3.2 | MIT OR Apache-2.0 |
| pin-project-lite | 0.2.19 | Apache-2.0 OR MIT |
| pkg-config | 0.3.34 | MIT OR Apache-2.0 |
| png | 0.18.1 | MIT OR Apache-2.0 |
| polling | 3.11.0 | Apache-2.0 OR MIT |
| pollster | 1.0.3 | MIT OR Apache-2.0 |
| presser | 0.3.1 | MIT OR Apache-2.0 |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 |
| profiling | 1.0.18 | MIT OR Apache-2.0 |
| pxfm | 0.1.30 | BSD-3-Clause OR Apache-2.0 |
| quick-xml | 0.41.0 | MIT |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| raw-window-handle | 0.6.2 | MIT OR Apache-2.0 OR Zlib |
| regex | 1.13.2 | MIT OR Apache-2.0 |
| regex-automata | 0.4.19 | MIT OR Apache-2.0 |
| regex-syntax | 0.8.12 | MIT OR Apache-2.0 |
| renderdoc-sys | 1.1.0 | MIT OR Apache-2.0 |
| rustc-hash | 1.1.0 | Apache-2.0/MIT |
| rustix | 0.38.44 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| rustix | 1.1.6 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT |
| scoped-tls | 1.0.1 | MIT/Apache-2.0 |
| scopeguard | 1.2.0 | MIT OR Apache-2.0 |
| sctk-adwaita | 0.10.1 | MIT |
| serde | 1.0.229 | MIT OR Apache-2.0 |
| serde_core | 1.0.229 | MIT OR Apache-2.0 |
| shlex | 2.0.1 | MIT OR Apache-2.0 |
| simd-adler32 | 0.3.10 | MIT |
| slab | 0.4.12 | MIT |
| smallvec | 1.16.6 | MIT OR Apache-2.0 |
| smithay-client-toolkit | 0.19.2 | MIT |
| smol_str | 0.2.2 | MIT OR Apache-2.0 |
| spirv | 0.4.0+sdk-1.4.341.0 | Apache-2.0 |
| static_assertions | 1.1.0 | MIT OR Apache-2.0 |
| strict-num | 0.1.1 | MIT |
| syn | 2.0.119 | MIT OR Apache-2.0 |
| syn | 3.0.10 | MIT OR Apache-2.0 |
| thiserror | 1.0.69 | MIT OR Apache-2.0 |
| thiserror | 2.0.21 | MIT OR Apache-2.0 |
| thiserror-impl | 1.0.69 | MIT OR Apache-2.0 |
| thiserror-impl | 2.0.21 | MIT OR Apache-2.0 |
| tiny-skia | 0.11.4 | BSD-3-Clause |
| tiny-skia-path | 0.11.4 | BSD-3-Clause |
| tracing | 0.1.44 | MIT |
| tracing-core | 0.1.36 | MIT |
| ttf-parser | 0.25.1 | MIT OR Apache-2.0 |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-width | 0.2.3 | MIT OR Apache-2.0 |
| utf8parse | 0.2.2 | Apache-2.0 OR MIT |
| version_check | 0.9.5 | MIT/Apache-2.0 |
| wayland-backend | 0.3.17 | MIT |
| wayland-client | 0.31.15 | MIT |
| wayland-csd-frame | 0.3.0 | MIT |
| wayland-cursor | 0.31.14 | MIT |
| wayland-protocols | 0.32.13 | MIT |
| wayland-protocols-plasma | 0.3.12 | MIT |
| wayland-protocols-wlr | 0.3.12 | MIT |
| wayland-scanner | 0.31.11 | MIT |
| wayland-sys | 0.31.11 | MIT |
| wgpu | 30.0.2 | MIT OR Apache-2.0 |
| wgpu-core | 30.0.2 | MIT OR Apache-2.0 |
| wgpu-core-deps-windows-linux-android | 30.0.2 | MIT OR Apache-2.0 |
| wgpu-hal | 30.0.2 | MIT OR Apache-2.0 |
| wgpu-naga-bridge | 30.0.2 | MIT OR Apache-2.0 |
| wgpu-types | 30.0.2 | MIT OR Apache-2.0 |
| winit | 0.30.13 | Apache-2.0 |
| x11-dl | 2.21.0 | MIT |
| x11rb | 0.13.2 | MIT OR Apache-2.0 |
| x11rb-protocol | 0.13.2 | MIT OR Apache-2.0 |
| xcursor | 0.3.12 | MIT |
| xkbcommon-dl | 0.4.2 | MIT |
| xkeysym | 0.2.1 | MIT OR Apache-2.0 OR Zlib |
| zerocopy | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| zerocopy-derive | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| zlib-rs | 0.6.9 | Zlib |
