# ADR 0005 — PaperEdgeNet contrafactual como substituição progressiva das heurísticas de borda

Data: 2026-12-07. Status: scaffold sintético medido; sem promoção para produção.

## Decisão

Seguir a filosofia tinygrad/openpilot já adotada pelo repositório — modelo pequeno, pouco código,
holdout honesto e deleção do que não melhora métrica — sem trocar a stack PyTorch → ONNX → ONNX
Runtime. A percepção da folha deve migrar progressivamente de condições fotométricas específicas
para evidência aprendida, começando pela validação local de borda física.

A primeira unidade é uma `PaperEdgeNet` sobre faixas RGB nativas perpendicular à borda candidata.
Ela separa três saídas: distribuição categórica de deslocamento, probabilidade de borda física e
probabilidade de evidência suficiente. A separação evita interpretar argmax de posição como prova
de existência da borda.

## Por que contrafactual

Os bugs recentes não eram falhas de gradiente; eram falhas de interpretação física. Tinta grossa,
sombra low-chroma, print saturado, mesa colorida e objetos claros atrás da mesa podem produzir
transições fotométricas semelhantes. O gerador `tools/train/paper_edge_dataset.py` cria famílias
quase idênticas cuja interpretação depende de contexto, e marca casos sem evidência suficiente como
`valid=0` em vez de forçar uma resposta.

## Limites

- O scaffold é sintético e não autoriza substituir o validador clássico.
- SmartDoc/MIDV e vídeos próprios ainda não foram incorporados.
- Pairs pixel-identical com verdades diferentes são impossíveis de separar; eles devem produzir
  HOLD/REJECT, não confiança inventada.
- A promoção exige vitória em holdout real, nos regression fixtures C++ e no orçamento de CPU.

## Medição inicial do scaffold

Modelo de 3.303 parâmetros, 2.500 iterações, 500 amostras sintéticas com seeds não treinadas:
recall positivo utilizável 0,910, falso aceite agregado 0,0328, acerto exato de deslocamento 0,935,
rejeição de validade ambígua 0,4957 e calibration gap -0,0151. Uma sonda por família ainda mostrou
cerca de 16% de aceite em `internal_low_chroma_shadow`. Portanto o resultado é suficiente para
manter o benchmark e iterar dados/modelo, mas insuficiente para substituir o validador clássico.

A primeira comparação leave-one-family-out também expôs generalização fraca de
`physical_bright_beyond_dark` quando essa família foi totalmente removida do treino. Isso reforça
que famílias contrafactuais precisam ser cobertas por dados reais ou por composição de atributos,
não apenas por seeds novas do mesmo gerador.
