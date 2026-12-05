# Luz — motor de jogo com path tracing em tempo real (Rust + wgpu)

**Luz** é um port para Rust do projeto Godot `path_tracing` deste repositório,
transformado em um pequeno motor de jogo próprio: cena, materiais, luzes,
câmera em primeira pessoa com colisão, entrada de teclado/mouse **e** de toque
(celular), janela, renderização *offline* e um path tracer Monte Carlo na GPU
escrito em WGSL (compute shaders via [`wgpu`](https://wgpu.rs)).

![Galeria renderizada em 4K (reduzida para 1280×720)](docs/gallery_4k_preview.png)

| Cornell box, 512×512, 1024 spp | Materiais (difuso, plástico, metal, vidro × rugosidade) |
|---|---|
| ![](docs/cornell_1024spp.png) | ![](docs/materials_256spp.png) |

> **Como as imagens e números deste documento foram obtidos:** Linux x86_64,
> Vulkan via **Mesa lavapipe (GPU por software, na CPU, 4 núcleos)**, a mesma
> condição usada no projeto Godot. O motor **não foi executado em uma GPU
> física nem em um celular** neste ambiente; em uma GPU real ele é ordens de
> grandeza mais rápido. Ver [Limitações](#limitações).

---

## Sumário

1. [O que foi portado do Godot](#o-que-foi-portado-do-godot)
2. [Requisitos e execução](#requisitos-e-execução)
3. [Controles (computador e celular)](#controles-computador-e-celular)
4. [Cena "Orla à noite" e o oceano](#cena-orla-à-noite-e-o-oceano)
5. [Renderização em 4K](#renderização-em-4k)
6. [Otimizações sem perda de qualidade](#otimizações-sem-perda-de-qualidade)
7. [Arquitetura](#arquitetura)
8. [Requisitos do Rust atendidos](#requisitos-do-rust-atendidos)
9. [Testes](#testes)
10. [Android](#android)
11. [Licenças](#licenças)
12. [Limitações](#limitações)

---

## O que foi portado do Godot

| Godot (`path_tracing/`) | Rust (`rust_engine/`) |
|---|---|
| `core/path_tracer.gd`, `gpu_renderer.gd` | `src/renderer/mod.rs` (máquina de estados de acumulação, passes, captura) |
| `acceleration/bvh_builder.gd` (BLAS/TLAS, SAH) | `src/bvh.rs` + `src/gpu_scene.rs` — SAH com *binning* nos **3 eixos** (o GDScript usava só o maior eixo, por custo) |
| `materials/path_tracing_material.gd` | `src/material.rs` (GGX, metal, dielétrico, *clearcoat*, translucência, meio absorvente, xadrez) |
| luzes (`OmniLight3D`, `SpotLight3D`, `DirectionalLight3D`, `AreaLight3D`) | `src/light.rs` (ponto/esfera, spot, sol com disco angular, retângulo) + triângulos emissivos |
| `WorldEnvironment` / céu / HDRI | `src/sky.rs` (gradiente, uniforme, HDRI equiretangular com *importance sampling*) |
| `shaders/include/*.glslinc` | `shaders/*.wgsl` (mesmos algoritmos: NEE, MIS, roleta russa com η², VNDF, Sobol com Owen, À-Trous) |
| `ui/` + controles de toque | `src/input.rs` (teclado/mouse, joystick virtual, botões) + `src/app.rs` (janela) |
| `tests/test_runner.gd` | `tests/gpu.rs` (testes analíticos na GPU) + testes unitários |

O transporte de luz é o mesmo: *path tracing* unidirecional com *next event
estimation* (raios de sombra), *multiple importance sampling* (heurística de
potência), roleta russa, BSDF com amostragem das normais visíveis do GGX,
dielétrico do PBRT-v4, *clearcoat*, absorção de Beer–Lambert, céu com
*importance sampling* por CDF marginal/condicional, seleção de luzes por
potência, sequência de Sobol embaralhada (Owen) nas primeiras 12 dimensões,
amostragem adaptativa por limiar de ruído, reprojeção temporal e o *denoiser*
À-Trous guiado por variância (SVGF).

## Requisitos e execução

* Rust **1.87** ou mais novo (`edition = "2024"`).
* GPU com Vulkan, Metal ou DirectX 12 (qualquer GPU dos últimos ~8 anos). Em
  Linux sem GPU funciona com Mesa lavapipe (`VK_ICD_FILENAMES=.../lvp_icd.json`).
* Linux: `libxkbcommon-x11` (já presente em qualquer desktop) para a janela.

```bash
cd rust_engine
cargo run --release                          # orla à noite com oceano, andando
cargo run --release -- --scene gallery       # galeria ao ar livre
cargo run --release -- --scene cornell       # Cornell box
cargo run --release -- --scene materials     # grade de materiais
cargo run --release -- --4k                  # resolução interna 3840x2160
cargo run --release -- --hdri ceu.hdr        # céu a partir de um HDRI
cargo run --release -- --help                # todas as opções

# Renderização offline (sem janela) em 4K, com limiar de ruído:
cargo run --release -- --render galeria_4k.png --scene gallery --4k --spp 1024 --threshold 0.01
```

## Controles (computador e celular)

**Computador**

| Ação | Tecla |
|---|---|
| Olhar | clique para capturar o mouse (Esc solta) **ou** arraste com o botão direito |
| Andar | W A S D / setas · Shift corre |
| Subir / descer (modo voo) | Espaço ou E / Q ou Ctrl |
| Andar ↔ voar | F (andando há gravidade, colisão e degraus de até 45 cm) |
| Reiniciar acumulação | R |
| Denoiser / reprojeção temporal | N / T |
| Visualizações de depuração | V (final, albedo, normal, profundidade, erro relativo, amostras por pixel, máscara adaptativa) |
| Tonemapper / exposição | Tab / + e − |
| Alternar 4K interno | K |
| Captura PNG / HDR | P / H |
| Menu (cenário: cidade e mar ou teste, iluminação pré-calculada, opções da imagem) | F1 ou o botão **Menu** no canto superior esquerdo |
| Animações da cena | M |
| Tela cheia | F11 |

**Celular / tablet** (e qualquer tela de toque)

* **Metade esquerda**: um joystick virtual aparece onde o dedo toca; empurrar
  até a borda faz correr.
* **Metade direita**: arrastar gira a câmera.
* **Botões redondos** (canto inferior direito, modo voo): subir / descer.
* **Botão Menu** (canto superior esquerdo): o mesmo menu do computador.
* Vários dedos ao mesmo tempo (andar e olhar juntos). Os controles são
  desenhados pelo próprio *shader* de exibição, sem biblioteca de UI.

![Controles de toque (joystick e botões) desenhados sobre a imagem, modo voo, `--mobile`](docs/mobile_controls.png)

A lógica de entrada (`src/input.rs`) não depende da janela e tem testes
unitários; `src/app.rs` só traduz eventos do `winit` para ela.

## Cena "Orla à noite" e o oceano

A cena inicial (`--scene beach`) é uma réplica de uma foto noturna de uma
orla tirada de um píer. No menu, em **Cenário**, dois botões alternam entre
**Cidade e mar** (esta cena) e **Cenário de teste** (a galeria com esferas e
materiais); Cornell box e grade de materiais ficam em "Outros testes".

A foto (2000×1125) foi medida pixel a pixel e a cena usa a mesma câmera: cada
prédio, os postes mais brilhantes do centro, os dois holofotes, as árvores
iluminadas e as palmeiras são colocados onde o raio que passa pelo seu pixel
encontra a orla, com a altura que faz o topo cair na linha medida
(`photo_towers()` em `src/beach.rs` lista as 22 torres, da esquerda para a
direita). O que foi reproduzido: a vista oblíqua de uma baía (orla perto à
direita, sumindo à esquerda, onde só restam luzinhas distantes); torres de 20 a
35 andares, escuras com janelas quentes acesas, algumas com varandas acesas em
faixas, uma com a escada iluminada em faixa vertical, torres com o topo aceso,
um prédio baixo branco com letreiro vertical rosa e a torre larga da direita
cheia de janelas; postes amarelados em postes altos, um grupo mais forte no
centro, dois holofotes brancos à direita, árvores verdes iluminadas no
centro, palmeiras em silhueta à direita; nuvens escuras amarronzadas
iluminadas pela cidade; mar escuro e picado com reflexos partidos embaixo de
cada luz e pequenas ondas quebrando na areia. As ondas se movem e quebram na areia (desligue
**Animações (ondas)** no menu para congelar o mar e deixar a imagem convergir).

![Réplica da foto: orla à noite, 1600×900, 128 amostras por pixel](docs/beach_night.png)

Como foi feito (`src/beach.rs`, `src/ocean.rs`, `shaders/ocean.wgsl`):

* **Oceano analítico.** O mar não é uma malha: é uma função de altura
  `h(x, z, t)` traçada diretamente no shader (marcha do raio dentro da faixa
  de altura das ondas + bisseção, normais pelas derivadas analíticas). Por isso
  animar as ondas não exige reconstruir a BVH a cada quadro.
* **Ondas chegando e quebrando.** Duas ondulações viajam em direção à praia;
  conforme a profundidade diminui (o fundo sobe 1:22) elas crescem
  (*shoaling*), ficam com cristas pontudas, inclinam para a frente e têm a
  altura limitada a ~0,4 × profundidade (quebra por profundidade). Na zona de
  arrebentação aparece espuma na frente e atrás das cristas, e uma lâmina de
  água sobe e desce na areia (*swash*), com espuma na borda. A areia abaixo do
  alcance das ondas fica mais escura e brilhante (molhada).
* **Ondulação do vento.** 8 trens de ondas curtas com a dispersão de águas
  profundas (ω² = g·k). Ondas menores que o pixel (no mar distante, visto quase
  rasante, um pixel cobre metros de água) não são traçadas uma a uma: a
  variância das suas inclinações vira rugosidade do material (como no LEAN
  mapping / Cox–Munk). É isso que transforma cada poste numa faixa contínua de
  reflexo, como na foto, em vez de pontos soltos.
* **Centenas de luzes.** ~150 postes, holofotes e luzes de aviação nos
  prédios. A escolha da luz usa amostragem por importância reamostrada (RIS,
  Talbot et al. 2005): 8 candidatas sorteadas pela potência, fica uma com
  probabilidade proporcional à contribuição real (BSDF × cosseno × luz). Sem
  isso o reflexo de cada poste na água aparecia só como ruído.
* **Fachadas procedurais.** Janelas em grade (três estilos: janelas, varandas
  contínuas, faixas de vidro), uma fração acesa com tons quentes ou frios e
  brilho variado, o resto vidro escuro. A luz das janelas é vista pelos raios
  (câmera, reflexos), sem entrar na amostragem de luzes.
* **Brilho da lente (*bloom*).** O halo em volta dos postes na foto vem da
  lente da câmera; aqui é uma convolução de toda a imagem (sem limiar,
  conserva a energia), com tamanho fixo em relação à largura da imagem.
* **Mar animado sem ruído excessivo.** Quando só o mar se move, a imagem não é
  zerada: ela é reaproveitada como num movimento de câmera, com histórico
  curto (8 quadros), para as ondas não deixarem rastro.

Testes: `calm_ocean_is_traced_at_sea_level` (mar calmo com albedo 0,5 sob céu
branco uniforme = 0,5; medido 0,4999) e um teste da construção da cena.
Para gerar a imagem de cima de outro ponto de vista:
`cargo run --release --example beach_shot -- saida.png x y z yaw pitch tempo spp`.

Limitações honestas: as posições, alturas e larguras vêm da foto, mas a
profundidade de cada prédio (quão atrás da orla ele está) e o lado que não
aparece foram estimados; as fachadas são grades de janelas procedurais, não os
desenhos reais de cada prédio (por exemplo, o padrão irregular de uma das
torres do centro não foi copiado); a câmera do celular tem ruído, nitidez e
tons próprios que não foram imitados; as ondas são um campo de altura, sem a
crista que se enrola nem respingos; andar para dentro do mar leva ao fundo
de areia.

## Renderização em 4K

* `--4k` (3840×2160) ou `--8k` (7680×4320), ou `--size LxA` qualquer, na
  janela ou *offline*. Na janela a imagem interna é reduzida para o tamanho da
  janela por média de caixa (até 4×4 amostras por pixel de tela), sem *aliasing*.
* Memória por pixel: **88 bytes** com reprojeção temporal (60 sem), contra 156
  na versão Godot — **≈ 700 MiB em 4K**. Conseguido com:
  histórico R32F em textura *array* atualizado no lugar (`read_write`, sem
  *ping-pong*: 20 B/px), guias do *denoiser* em RGBA16F, lista de pixels ativos
  de 4 B/px, e o histórico "hold" + normais anteriores só quando a reprojeção
  temporal está ligada.
* Cada amostra por pixel é um *dispatch* separado: em 4K nenhum *dispatch*
  longo dispara o *watchdog* (TDR) do driver.
* O número de amostras por quadro se ajusta ao alvo de FPS (`--fps`); a
  resolução nunca é reduzida.

Render de exemplo, gerado com

```bash
cargo run --release -- --render galeria_4k.png --scene gallery --4k --spp 64 --batch 8
```

* 3840×2160, 97 988 triângulos, até 64 spp com limiar de ruído padrão
  (40,8 % dos pixels pararam antes de 64 amostras), *denoiser* padrão;
* 696 MiB de alvos de renderização; **5 min 10 s na GPU por software**
  (lavapipe, 4 núcleos de CPU) — numa GPU dedicada é questão de segundos.

Arquivo 4K completo: [`docs/gallery_4k_64spp.png`](docs/gallery_4k_64spp.png).
Recorte 1:1 (pixels 4K sem redução):

![Recorte 1:1 do render 4K](docs/gallery_4k_crop_1to1.png)

## Otimizações sem perda de qualidade

Toda otimização foi escolhida para **não alterar o valor esperado da imagem**
(não introduz viés) ou é **desligada automaticamente** quando poderia afetar
detalhes. Cada uma foi medida contra uma referência de 8192 amostras por pixel
(sem *denoiser*, sem limiar) com `cargo run --release --example quality`.

### 1. Limiar de ruído (amostragem adaptativa) + compactação

Um pixel para de receber amostras quando já tem o mínimo de amostras
(32 por padrão) **e** o erro padrão relativo da média,
`sqrt(Var[média]) / luminância`, está abaixo do limiar (0,5 % por padrão)
**em toda a vizinhança 3×3**. O máximo da vizinhança evita parar um pixel que
só parece convergido porque um caminho raro e brilhante ainda não foi
amostrado. Isso é o mesmo critério do *noise threshold* do Blender Cycles e da
versão Godot.

Novo nesta versão: **compactação**. Os pixels que ainda precisam de amostras
são gravados numa lista (um único atômico global por bloco 8×8 mantém os
pixels de cada bloco juntos) e o path tracer é despachado *indiretamente* só
sobre a lista. Sem isso, pixels convergidos ficam ociosos ao lado de pixels
ativos no mesmo *warp*/*wavefront* da GPU e a amostragem adaptativa economiza
amostras mas **não tempo** — foi exatamente o que a primeira medição mostrou
(75 s com e sem limiar).

Medições (PSNR da imagem final de 8 bits contra a referência; maior é melhor;
"p99" = 99º percentil do erro relativo por pixel, medido na estimativa HDR
antes do *denoiser*; tempos na GPU por software):

**Galeria, 160×160, referência 8192 spp, limiar 1 %**

| Modo | spp médio | tempo | PSNR | p99 |
|---|---:|---:|---:|---:|
| uniforme 2048 spp | 2048 | 47,3 s | 34,04 dB | 0,186 |
| **adaptativo** (máx. 2048) | **1247** | **39,5 s** | **34,04 dB** | 0,186 |
| uniforme com o mesmo total de amostras | 1248 | 24,1 s | 34,19 dB | 0,178 |
| adaptativo + denoiser (padrão) | 1247 | 42,7 s | **35,68 dB** | 0,186 |

**Cornell box, 128×128, referência 16384 spp, limiar 1 %**

| Modo | spp médio | tempo | PSNR | p99 |
|---|---:|---:|---:|---:|
| uniforme 4096 spp | 4096 | 35,7 s | 53,87 dB | 0,050 |
| **adaptativo** (máx. 4096) | **3686** | 33,7 s | 53,59 dB | 0,050 |
| uniforme com o mesmo total de amostras | 3687 | 30,3 s | 53,65 dB | 0,053 |
| adaptativo + denoiser (padrão) | 3686 | 35,4 s | 53,55 dB | 0,050 |

Leitura honesta dos números:

* O ganho do limiar é chegar à **mesma qualidade do máximo de amostras
  gastando menos**: na galeria, o mesmo PSNR e o mesmo p99 de 2048 spp com
  39 % menos amostras e 16 % menos tempo (39,5 s × 47,3 s); na Cornell, 10 %
  menos amostras e 6 % menos tempo, com −0,28 dB (dentro do ruído da própria
  referência).
* Com o **mesmo número de amostras** o adaptativo **não** é melhor que o
  uniforme nestas duas cenas: −0,06 dB na Cornell e −0,15 dB na galeria (p99
  0,186 × 0,178). O uniforme com o mesmo total, porém, não sabe de antemão
  quando parar; o limiar é o que decide isso pixel a pixel.
* O tempo cai menos que as amostras porque os pixels que convergem primeiro são
  os baratos (céu, superfícies ao sol); os caros (vidro, cáusticas) continuam
  recebendo amostras — é a decisão correta para a qualidade.
* Na galeria o PSNR bruto para de subir perto de 34 dB a partir de 256 spp: a
  própria referência de 8192 spp ainda tem ruído nas cáusticas do vidro, então
  diferenças menores que ~0,2 dB nessa cena estão dentro do ruído da medição.
* Com a compactação o tempo acompanha as amostras realmente traçadas
  (antes dela, na galeria, o adaptativo levava exatamente o mesmo tempo que o
  uniforme: 75,1 s × 75,1 s). Resta um custo fixo pequeno por quadro (máscara
  + lista), visível na Cornell (33,7 s × 30,3 s com o mesmo total de amostras).
* Um pixel só para quando o seu erro padrão (e o dos 8 vizinhos) está abaixo
  do limiar: 0,5 % no padrão, abaixo de um nível de cinza de 8 bits. Diminuir
  o limiar nunca piora a imagem, só aumenta o tempo.

### 2. Denoiser que se desliga sozinho

PSNR (dB) contra a referência. "Simples" é o filtro como na versão Godot
(sempre ligado); "padrão" é o novo, com o desvanecimento por ruído visível e
a trava de confiança de 1 erro padrão:

| spp | Cornell bruto | Cornell simples | **Cornell padrão** | Galeria bruto | Galeria simples | **Galeria padrão** |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 31,78 | 39,62 | **39,40** | 30,09 | 30,95 | **31,23** |
| 64 | 38,29 | 42,18 | **43,37** | 32,80 | 32,62 | **33,75** |
| 256 | 44,81 | 46,06 | **47,14** | 34,02 | 34,23 | **35,43** |
| 1024 | 50,20 | 48,45 | **50,54** | 34,02 | 33,43 | **35,27** |
| 4096 (adaptativo) | 53,59 | — | **53,55** | — | — | — |
| 2048 (adaptativo) | — | — | — | 34,04 | — | **35,68** |

O filtro simples **piorava** a imagem com muitas amostras (−1,75 dB na Cornell
a 1024 spp): metade do erro quadrático vinha de 1 % dos pixels, as bordas da
luz do teto, cuja variância de *anti-aliasing* o filtro confundia com ruído.
Duas regras resolveram:

1. **Desvanecimento por ruído visível**: o erro padrão do pixel é passado pela
   exposição, *tonemapping* e sRGB e medido em níveis de 8 bits; abaixo de 1
   nível o pixel é mostrado sem filtro, acima de 3 o filtro age por completo.
2. **Trava de confiança**: o valor filtrado é limitado a ±k erros padrão da
   estimativa não enviesada do próprio pixel, com k(n) = 1 + 32/n (n =
   amostras do pixel: 3 com 16 amostras, ≈1 a partir de 256, porque com
   poucas amostras a própria estimativa da variância é incerta). Com poucas
   amostras o filtro age quase livremente; conforme elas se acumulam a trava
   prende o resultado à estimativa correta.

Com isso o *denoiser* padrão é **melhor que a imagem bruta em todos os níveis
medidos** nas duas cenas (+0,3 a +7,6 dB) e, numa imagem praticamente
convergida (4096 spp), fica igual a ela (−0,04 dB, dentro do ruído da própria
referência). Números completos em
[`docs/quality_measurements.txt`](docs/quality_measurements.txt).

### 3. Seleção de luzes em dois grupos

Na versão Godot cada luz era escolhida com probabilidade proporcional à sua
potência, e o sol e o céu recebiam uma "potência" proporcional ao quadrado do
raio da cena (π R² E). Numa cena externa grande isso fazia as luzes locais
quase nunca serem amostradas: o painel do pavilhão da galeria tinha 0,2 % de
chance, e sob o pavilhão a imagem ficava cheia de pontos escuros que nem o
*denoiser* removia. Agora as luzes infinitas (céu, sol, ponderadas pela
irradiância) e as locais (pontuais, spot, retângulos, triângulos emissivos,
ponderadas pela potência) recebem ½ da escolha cada uma, como a divisão de
luzes infinitas do amostrador do PBRT-v4. Qualquer distribuição mantém o
estimador não enviesado: o teste `light_selection_is_unbiased_with_mixed_lights`
confere que a imagem com todas as luzes é igual à soma das imagens com cada
luz sozinha (diferença medida: 0,011 %).

Efeito medido na galeria (PSNR bruto, sem *denoiser*, contra a referência de
8192 spp): 27,56 → 30,09 dB com 16 spp, 30,40 → 32,80 com 64, 32,70 → 34,02
com 256 e 33,60 → 34,02 com 1024 — melhor em todos os níveis, sem custo extra.

### 4. Iluminação pré-calculada (opção do menu)

No menu (botão **Menu** ou F1) há a opção **Pré-calcular iluminação**. Ao
clicar, o motor calcula antes a luz de **todas as superfícies da cena, vistas
pela câmera ou não**: raios saem de pontos aleatórios de todo o volume da
cena, em direções aleatórias, e em cada superfície difusa atingida um caminho
completo (com raio de sombra e MIS, como no path tracer) estima a luz que
chega ali. O resultado fica numa tabela *hash* no espaço do mundo (células de
~1 cm na Cornell, ~35 cm na galeria; 10 a 40 MB). Depois disso, quando um
caminho chega a uma superfície difusa **depois do primeiro rebote**, ele usa o
valor da tabela em vez de continuar rebatendo.

![Menu com a iluminação pré-calculada pronta](docs/menu_precomputed_lighting.png)

Continua exato, pixel a pixel: o primeiro ponto visto (texturas, xadrez,
sombras diretas nítidas), espelhos e vidro (a tabela nunca é vista
diretamente nem por reflexo) e reflexos polidos. A tabela só é lida depois de
um rebote áspero e a mais de duas células de distância, para que cantos e
sombras de contato continuem traçados. É uma aproximação (a luz é a média da
célula), mas o teste `precomputed_lighting_matches_closed_box` confere o caso
analítico (erro de 0,008 %) e as medições abaixo não mostram perda.

Medições (PSNR contra a referência, sem *denoiser*, GPU por software):

| Cornell 128×128 | sem pré-cálculo | com pré-cálculo (Alta, 46 s uma vez) |
|---|---:|---:|
| 16 spp | 31,78 dB · 0,7 s | **35,40 dB** · 0,1 s |
| 64 spp | 38,29 dB · 1,2 s | **43,08 dB** · 0,3 s |
| 256 spp | 44,81 dB · 3,7 s | **50,64 dB** · 1,6 s |
| 1024 spp | 50,20 dB · 11,3 s | **54,83 dB** · 6,0 s |

| Galeria 160×160 | sem pré-cálculo | com pré-cálculo (Alta, 35 s uma vez) |
|---|---:|---:|
| 16 spp | 30,09 dB · 1,3 s | **30,67 dB** · 0,5 s |
| 64 spp | 32,80 dB · 2,1 s | **33,37 dB** · 1,7 s |
| 256 spp | 34,02 dB · 7,3 s | **34,23 dB** · 6,5 s |
| 1024 spp | 34,02 dB · 28,1 s | **34,33 dB** · 27,2 s |

Leitura honesta:

* Na Cornell (luz quase toda indireta) 256 amostras com pré-cálculo já são
  melhores que 1024 sem (50,6 × 50,2 dB) em 1,6 s em vez de 11,3 s: cerca de
  **7× mais rápido** para a mesma qualidade, sem contar o pré-cálculo, que é
  feito uma vez só.
* Na galeria (luz quase toda direta, do sol e do céu) o ganho é pequeno
  (+0,2 a +0,6 dB, até 20 % menos tempo): o ruído que sobra vem da luz direta,
  que continua calculada por pixel.
* As três qualidades (Rápida, Alta, Máxima) deram quase o mesmo resultado
  nessas cenas; "Rápida" já basta para elas.
* Com o pré-cálculo, o *denoiser* a partir de 256 amostras **piora** um pouco
  a Cornell (−0,3 a −0,4 dB); para a melhor imagem parada, desligue o
  redutor de ruído no menu.
* A tabela vale para a cena como estava: se algo se mexe (animações, objetos)
  ela deixa de ser usada até ser calculada de novo (o menu avisa). As
  animações são pausadas ao pré-calcular.
* Precisa de 9 *storage buffers* por shader. As GPUs de PC têm; não pude
  conferir a de cada celular (o mínimo garantido é 8). Numa GPU sem esse
  limite a opção aparece como não suportada e o resto funciona igual.

Números completos em [`docs/quality_measurements.txt`](docs/quality_measurements.txt)
(`cargo run --release --example quality -- cornell 128 16384 1024 0 cache`).
Na linha de comando: `--bake fast|high|max` antes de `--render`.

### 5. Outras (exatas, não mudam o valor esperado)

* **Sobol com embaralhamento de Owen** nas primeiras 12 dimensões: menos ruído
  pelo mesmo número de amostras (estratificação), estimador continua não
  enviesado.
* **BVH de dois níveis com SAH em 3 eixos** (16 *bins*), nós de 32 bytes,
  travessia "filho mais próximo primeiro" com pilha de distâncias, teste de
  caixa robusto (Ize 2013): só muda a velocidade, nunca o resultado.
* **Reprojeção temporal com "hold"**: enquanto a câmera se move, o histórico é
  reprojetado (resposta imediata); quando ela para, a acumulação recomeça do
  zero e a imagem antiga só é mostrada até a nova ter mais amostras — a imagem
  final **não contém nenhuma amostra reprojetada** (testado:
  `temporal_reuse_leaves_no_reprojected_samples`).
* Guias do *denoiser* (normal/profundidade/albedo) recalculadas só quando a
  câmera ou a cena mudam; envio à GPU só do que mudou na cena.
* Alvo de FPS: ajusta amostras por quadro, nunca a resolução.

## Arquitetura

```
src/
  main.rs        linha de comando (janela ou --render)
  lib.rs         crate `luz`
  app.rs         janela (winit), superfície wgpu, laço de quadros, atalhos
  input.rs       teclado/mouse e toque (joystick virtual), sem dependência de janela
  camera.rs      câmera, controlador primeira pessoa (voo / andar com colisão)
  scene.rs       cena: malhas, materiais, instâncias, luzes, céu, animações
  mesh.rs        malhas e geradores (plano, caixa, esfera, cilindro, toro, terreno)
  material.rs    modelo de material (layout GPU de 112 bytes)
  light.rs       luzes analíticas
  sky.rs         céu / HDRI e CDFs para importance sampling
  bvh.rs         BVH SAH (CPU), usada para BLAS e TLAS
  gpu_scene.rs   empacotamento incremental da cena para a GPU (+ raycast na CPU para colisão)
  scenes.rs      cenas de demonstração
  headless.rs    renderização offline, PNG / HDR
  renderer/      path tracer (wgpu): mod.rs, params.rs, shaders.rs, sobol.rs
  android.rs     ponto de entrada Android
shaders/         WGSL: math, frame (RNG/Sobol), scene (BVH), bsdf, lights,
                 integrator, trace, guide, reproject, adaptive, args, denoise,
                 estimate, display
tests/gpu.rs     testes analíticos na GPU
examples/quality.rs  medição de qualidade das otimizações
```

Quadro a quadro: empacota e envia o que mudou → escolhe o modo (limpar /
reprojetar / *hold* / progressivo) → guias → máscara adaptativa + lista de
pixels ativos → argumentos indiretos → N *dispatches* de path tracing → À-Trous
→ *tonemapping* (ACES, Reinhard ou linear) + sobreposição de toque.

## Requisitos do Rust atendidos

* **Sem `unsafe`**: `unsafe_code = "deny"` no `Cargo.toml`. A única exceção é
  o atributo `#[unsafe(no_mangle)]` exigido pelo ponto de entrada Android
  (`android_main`, que a `android-activity` declara como `extern "Rust"`),
  com `#[allow]` local e comentário.
* `cargo fmt --check` limpo (`rustfmt.toml`: largura 140).
* `cargo clippy --all-targets -- -D warnings` limpo com `clippy::all` **e**
  `clippy::pedantic` (alguns *lints* de conversão numérica desligados de forma
  explícita no `Cargo.toml`, por serem inerentes a código de renderização).
* `missing_docs` ativo: toda a API pública documentada;
  `RUSTDOCFLAGS="-D warnings" cargo doc` limpo.
* Erros com tipos próprios (`RendererError`, `MeshError`, `HdriError`) que
  implementam `std::error::Error`; nenhum `unwrap` em caminho de produção
  que dependa de entrada do usuário.
* `rust-version`, licença, `Cargo.lock` versionado e `deny.toml`
  (`cargo deny check licenses`).

## Testes

```bash
cargo test                      # unitários + GPU (pulam se não houver GPU)
cargo run --release --example quality -- cornell 160 8192 1024 0.005
```

| Teste | O que verifica | Resultado medido |
|---|---|---|
| `white_furnace_convex` | esfera difusa (albedo 0,8) sob céu uniforme = 0,8 | 0,80008 |
| `closed_emissive_box` | dentro de caixa fechada emissiva Le=1, albedo 0,5: Le/(1−a) = 2 (todos os saltos, NEE+MIS+roleta) | 1,99975 |
| `lossless_materials_furnace` | vidro liso e espelho perfeito são invisíveis sob céu uniforme (= 1) | 1,00000 / 1,00000 |
| `point_light_irradiance` | plano sob luz pontual: a/π · I/h² | erro 0,002 % |
| `sun_irradiance` | sol a 60°: a/π · E · cos θ | erro < 0,001 % |
| `sphere_light_matches_point_light_far_away` | luz esférica (amostragem por cone) = I/d² | erro < 0,001 % |
| `temporal_reuse_leaves_no_reprojected_samples` | após mover e parar a câmera, todo pixel tem exatamente as amostras novas | ok |
| `light_selection_is_unbiased_with_mixed_lights` | céu + sol + luz pontual + quadrado emissivo juntos = soma das imagens com cada luz sozinha (linearidade; confere a seleção de luzes e o MIS) | diferença 0,011 % |
| `compacted_dispatch_samples_every_active_pixel_once` | despacho compactado: cada pixel ativo recebe exatamente uma amostra por passe (tamanho ímpar 37×29) | ok |
| unitários (24) | BVH × força bruta, BVH empacotada × força bruta, malhas, céu/CDFs, layouts GPU, câmera/colisão, entrada (teclado, joystick, botões), cenas | ok |
| `shaders_validate` | os 7 módulos WGSL passam no validador `naga` | ok |

Os testes de GPU pulam (sem falhar) quando não há adaptador. A interface
também foi exercitada de ponta a ponta numa janela X11 (Xvfb) com eventos de
teclado e mouse sintéticos (XTest): andar, girar a câmera, trocar a
visualização, captura de tela e sair.

## Android

O crate também é compilado como `cdylib` para `NativeActivity`
(`src/android.rs`, `winit` com `android-native-activity`). Com o NDK
instalado:

```bash
rustup target add aarch64-linux-android
cargo install cargo-apk          # MIT OR Apache-2.0
cargo apk build --release --lib
```

No celular o app abre na galeria, com resolução interna de 50 % da tela e os
controles de toque sempre visíveis.

Verificado neste ambiente: `cargo check` e
`cargo clippy -- -D warnings` para `aarch64-linux-android` passam sem avisos.
**Não** foi possível gerar o APK (sem Android NDK/SDK aqui) nem testar num
aparelho; a lógica de toque é a mesma da versão desktop e tem testes
unitários, e pode ser vista no computador com `--mobile`.

## Licenças

Código: **MIT OR Apache-2.0**. Todas as dependências foram verificadas
(MIT, Apache-2.0, BSD, Zlib, ISC, Unicode — nenhuma *copyleft* obrigatória) e
os algoritmos/constantes de terceiros estão listados com suas licenças em
[`THIRD_PARTY.md`](THIRD_PARTY.md). Nenhum código de outros repositórios foi
copiado; as fontes foram artigos e a documentação/código-fonte das bibliotecas
usadas (`wgpu`, `winit`, `naga`), consultados localmente.

## Limitações

* Executado e medido **só com GPU por software** (lavapipe). Não foi possível
  testar numa GPU física nem num celular real neste ambiente. Os tempos acima
  são da CPU emulando a GPU; o que se compara entre eles é a proporção.
* Sem aceleração de hardware de ray tracing (RT cores): o `wgpu` ainda trata
  *ray queries* como recurso experimental; a travessia é a BVH em *compute
  shader* (como no modo "compute" do projeto Godot).
* Caminhos unidirecionais: cáusticas do sol através de vidro liso convergem
  devagar (como em qualquer path tracer unidirecional).
* Animações reiniciam a acumulação a cada quadro (desligadas por padrão; M
  liga).
* Importação de malhas (glTF/OBJ) ainda não existe: as cenas são criadas em
  código com os geradores de `mesh.rs`.
