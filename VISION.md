# VISION — DrawRemake

## 1. Problema central

Escrever e desenhar no papel físico oferece atrito tátil, ergonomia e liberdade cognitiva que telas e mesas digitalizadoras não reproduzem. O resultado, porém, fica preso no papel: fotografias e scanners perdem a temporalidade do traço, sofrem com sombras e não permitem interação ao vivo.

O DrawRemake transforma uma folha comum, uma caneta passiva comum e uma única câmera em uma superfície de entrada digital em tempo real. O usuário escreve no papel; o computador reconstrói a trajetória como tinta digital viva, com baixa latência e sem hardware ativo na caneta ou marcações proprietárias no papel.

## 2. Filosofia do produto

1. **Zero atrito:** nada de papel pontilhado, marcadores físicos, caneta eletrônica, sensores embutidos ou sincronização manual após a escrita.
2. **Tempo real é requisito de arquitetura:** latência, jitter e quedas de frame são tratados como defeitos de produto desde o primeiro protótipo.
3. **Honestidade visual:** incerteza nunca vira tinta. Quando a ponta está oculta ou o contato é ambíguo, o sistema expõe a incerteza e evita traços inventados.
4. **Hardware comum, software inteligente:** a complexidade deve estar no pipeline local de visão computacional, não em acessórios proprietários.
5. **Local e privado:** captura, inferência, armazenamento e renderização acontecem no computador do usuário; nuvem não faz parte do caminho interativo.
6. **Medir ou não existe:** cada afirmação sobre precisão, contato, robustez ou latência precisa ter métrica, fixture e relatório reproduzível.

## 3. Limites físicos honestos

“Caneta comum” significa uma caneta passiva não modificada; não significa qualquer objeto em qualquer condição. Uma câmera RGB monocular não pode recuperar informação que não capturou. O produto deve reconhecer e comunicar degradação quando houver:

- ponta da caneta totalmente oculta pela mão por tempo prolongado;
- caneta transparente ou com contraste insuficiente contra mão, papel e mesa;
- iluminação fraca o bastante para exigir exposição longa e gerar borrão de movimento;
- câmera tremendo, desfocada ou posicionada de forma que a folha ocupe uma área pequena demais;
- folha muito curvada ou ondulada, porque o plano usado pela homografia deixa de representar a superfície real;
- sombras duras ou objetos visuais indistinguíveis da caneta no campo de visão.

### Geometria recomendada de captura

A configuração de referência usa uma câmera fixa, frontal e elevada, olhando para a folha em ângulo oblíquo — aproximadamente 35° a 55° acima do plano da mesa — preferencialmente deslocada para o lado oposto à mão dominante. Uma visão perfeitamente zenital reduz a perspectiva, mas também remove grande parte da informação visual de altura necessária para distinguir contato de pairar. A interface deve orientar o posicionamento e medir a qualidade do setup, sem exigir precisão mecânica do usuário.

Sombras podem ajudar a inferir proximidade, mas não são requisito. O sistema não pode depender de uma luminária controlada para funcionar.

## 4. Experiência de usuário alvo

1. O usuário fixa uma câmera comum apontada para a mesa.
2. Coloca uma folha comum dentro do campo de visão.
3. O sistema detecta a folha, propõe os quatro cantos e permite correção manual rápida; nenhuma marca precisa ser desenhada no papel. O usuário pode informar A4/Letter/outro tamanho para coordenadas métricas, ou usar apenas coordenadas normalizadas.
4. O usuário encosta a caneta na folha ou a mantém brevemente visível para aquisição inicial.
5. A partir daí, a posição aparece como cursor/hover e os traços aparecem como tinta digital enquanto a escrita física acontece.
6. Se o sistema perde a ponta, detecta iluminação inadequada ou não consegue distinguir contato, ele mostra um estado específico e acionável — nunca falha em silêncio.

Metas de fricção:

- primeira configuração guiada: menos de 60 segundos;
- recalibração em um setup já conhecido: menos de 10 segundos;
- aquisição da caneta após entrar no campo de visão: menos de 1 segundo;
- recuperação após oclusão curta: menos de 300 ms depois de a ponta voltar a ficar visível.

## 5. Requisitos não negociáveis do MVP

Os números abaixo são medidos no **setup de referência**: folha A4 branca, câmera UVC 1280×720 a 60 fps em MJPEG, exposição controlada, CPU x86-64 com AVX2, sem GPU obrigatória, iluminação interna comum e ponta da caneta visível na maior parte do tempo. Câmeras mais lentas ou com buffering maior entram em modo degradado e devem informar a limitação.

| Área | Meta de produto | Como medir |
| --- | --- | --- |
| Taxa de amostragem | 60 amostras/s nominais; cada frame processado ou descartado explicitamente | contadores de frames processados, descartados e repetidos |
| Latência interna de visão | p95 ≤ 8 ms e p99 ≤ 12 ms por frame, do frame disponível até a amostra de tinta emitida | histograma por estágio em benchmark `release` |
| Latência ponta a ponta | alvo ≤ 50 ms no setup de referência, medida de evento físico a pixel na tela | teste com evento visual sincronizado/câmera de alta velocidade |
| Precisão posicional | erro mediano ≤ 1,5 mm e p95 ≤ 3 mm no plano da folha | comparação com ground truth anotado ou alvo mecânico |
| Jitter parado | p95 ≤ 0,5 mm com a caneta estacionária | desvio em janelas sem movimento real |
| Contato vs. pairar | F1 ≥ 0,97; início/fim mediano ≤ 1 frame e p95 ≤ 2 frames; falso contato < 0,5% dos frames de hover | corpus rotulado frame a frame |
| Oclusão | no máximo 100 ms de extrapolação; após isso, parar o traço em vez de adivinhar | testes com oclusão sintética e real |
| Calibração | sem marcas físicas; correção manual opcional; concluída em ≤ 10 s | teste de fluxo guiado |
| Estabilidade operacional | 10 minutos de sessão sem crescimento não explicado de memória nem acúmulo de fila | benchmark longo com telemetria |
| Privacidade | nenhum frame ou traço sai da máquina por padrão | revisão de dependências e teste de rede offline |

Essas metas não são garantia universal em qualquer webcam. O produto deve medir a cadeia real — captura, processamento e apresentação — e tornar a degradação visível quando a câmera ou o display forem o gargalo.

## 6. Escopo do MVP

O MVP precisa funcionar muito bem em um recorte pequeno antes de crescer.

### Dentro do escopo

1. **Fonte de vídeo intercambiável:** reprodução determinística de arquivos gravados e captura ao vivo de uma câmera UVC atrás da mesma interface.
2. **Calibração planar:** detecção/retificação da folha por homografia, com confirmação visual e correção manual dos cantos quando necessário.
3. **Aquisição e rastreamento de uma caneta:** um usuário, uma caneta, uma folha fixa; rastreamento subpixel da ponta e de pelo menos um segundo ponto do eixo da caneta.
4. **Classificação temporal de contato:** probabilidade de `hover`, `touch` e `uncertain` usando geometria, aparência, movimento, sombra quando existir e tinta depositada como confirmação — nunca tinta como única evidência.
5. **Tinta digital em tempo real:** canvas local com traço vetorial incremental, hover visual, indicação de confiança e interrupção honesta durante perda de tracking.
6. **Telemetria integrada:** tempos por estágio, FPS efetivo, descartes de frame, estado do tracker e qualidade da calibração visíveis em overlay.
7. **Ferramentas internas de validação:** gravação, reprodução, anotação de ponta/contato e avaliação offline de métricas.
8. **Execução local em CPU:** modelos pequenos exportados para ONNX; GPU é aceleração opcional, nunca requisito.

### Fora do escopo do MVP

- injeção de cursor ou eventos no sistema operacional;
- emulação completa de mesa digitalizadora com pressão/tilt via driver ou HID virtual;
- reconhecimento de escrita/OCR, formas ou comandos;
- múltiplas canetas, múltiplos usuários ou múltiplas folhas simultâneas;
- perseguir folha ou câmera em movimento amplo;
- pressão física real inferida;
- colaboração, sincronização em nuvem ou contas de usuário.

## 7. Visão de longo prazo

1. **Entrada no sistema operacional:** primeiro cursor absoluto em user space; depois integração tipo caneta. Emulação completa de digitizer provavelmente exigirá HID virtual/driver específico por sistema operacional e deve ser tratada como projeto separado.
2. **Pressão simulada:** largura e opacidade estimadas por velocidade, microvibração, deformação local, inclinação e modelo temporal — sempre rotuladas como estimativa.
3. **Entendimento do conteúdo:** reconhecimento de escrita, formas, diagramas, camadas e exportação estruturada.
4. **Gestos no papel:** comandos por marcações rápidas, margens ativas e gestos de hover, sem exigir papel impresso especial.
5. **Setup quase automático:** detecção contínua da folha, adaptação a mudanças de iluminação e autoavaliação da qualidade da câmera.
6. **Taxas maiores:** suporte a câmeras de 90/120 fps quando disponíveis, mantendo o modo 60 fps como referência comum.
7. **Personalização sem cadastro:** aprendizado local do estilo da caneta e da mão do usuário, com dados permanecendo na máquina.

## 8. Riscos centrais que orientam o MVP

1. **Contato vs. pairar é o risco científico principal.** Uma câmera monocular tem ambiguidade real de profundidade. O primeiro protótipo deve atacar esse problema com dados rotulados antes de polir interface.
2. **A ponta é pequena e frequentemente ocluída.** Modelos genéricos de mão não resolvem a ponta de uma caneta; o produto precisa de rastreamento específico e de um dataset próprio.
3. **Latência de webcam não depende só do software.** Buffers de driver, compressão, exposição automática e display podem dominar o atraso. Medição ponta a ponta é obrigatória.
4. **Diversidade de canetas e iluminação pode quebrar heurísticas.** Filtros de cor ou forma são apenas bootstrap, não a solução final.
5. **Falso contato é pior que contato perdido.** Um traço fantasma corrompe a confiança do usuário; ausência momentânea com feedback claro é mais aceitável.

## 9. Critério de aceite do MVP

O MVP só é aceito quando passar, no mínimo, por este conjunto de validação:

- corpus rotulado com pelo menos 5 canetas diferentes, 3 condições de iluminação, 2 usuários e 2 orientações de mão/papel;
- replay offline determinístico produzindo relatório de posição, contato, oclusão, FPS e latência por estágio;
- demonstração ao vivo de escrita contínua por 10 minutos no setup de referência, sem reinicialização manual;
- comparação visual entre o traço físico e o traço digital em folha de teste com linhas, curvas, círculos e texto curto;
- relatório honesto das condições em que o sistema falha, incluindo taxa e causa dominante.

O MVP não precisa parecer um produto final, mas precisa ser um instrumento de medição confiável. A interface de diagnóstico é parte do produto nesta fase, não um extra.
