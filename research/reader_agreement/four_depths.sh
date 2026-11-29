#!/bin/zsh
# Four-depth cross-fit and sharing fits on this machine (protocol.md, "Four depths: cross-fitting and sharing").
# Usage: research/reader_agreement/four_depths.sh STATES_FOLDER SEED
set -u
STATES=$1
SEED=$2
OUT=.cache/cogllm/reader-agreement/four-depths
LOG=$OUT/logs
mkdir -p $LOG
PY=(uv run -q --no-project --python 3.12 --with torch==2.9.1 --with numpy --with scipy python -m)
lane() { for cmd in "$@"; do eval "$cmd"; done }
lane "$PY research.reader_agreement.crossfit --out $OUT/crossfit --arm wide-reliability --layers $STATES --seed $SEED" \
  > $LOG/crossfit-$SEED.log 2>&1 &
lane "$PY research.reader_agreement.shared_space --stage fit --out $OUT/sharing --fit alone --share 12 --seed $SEED --layers $STATES" \
     "$PY research.reader_agreement.shared_space --stage fit --out $OUT/sharing --fit alone --share 100 --seed $SEED --layers $STATES" \
     "$PY research.reader_agreement.shared_space --stage fit --out $OUT/sharing --fit together --share 12 --seed $SEED --layers $STATES" \
  > $LOG/sharing-a-$SEED.log 2>&1 &
lane "$PY research.reader_agreement.shared_space --stage fit --out $OUT/sharing --fit together --share 100 --seed $SEED --layers $STATES" \
  > $LOG/sharing-b-$SEED.log 2>&1 &
lane "$PY research.reader_agreement.shared_space --stage fit --out $OUT/sharing --fit together-half --share 100 --seed $SEED --layers $STATES" \
  > $LOG/sharing-c-$SEED.log 2>&1 &
lane "$PY research.reader_agreement.shared_space --stage fit --out $OUT/sharing --fit together-half --share 12 --seed $SEED --layers $STATES" \
  > $LOG/sharing-d-$SEED.log 2>&1 &
wait
for share in 12 100; do
  $PY research.reader_agreement.shared_space --stage pool --out $OUT/sharing --share $share --seed $SEED \
    --fits alone together together-half > $LOG/pool-$share-$SEED.log 2>&1
done
echo done
