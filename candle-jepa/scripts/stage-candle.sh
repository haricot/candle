# Shared by check-candle.sh and reference.sh for non-default local paths.
# The caller owns the temporary directory and removes it on exit.
stage_candle() {
    local dir=$1 root=$2 checkout=$3 cache=$4
    mkdir -p "$dir/test/scripts"
    cp -R "$root"/{Cargo.toml,Cargo.lock,src,tests,examples} "$dir/test/"
    cp "$root"/scripts/{Cargo.toml,Cargo.lock,*.rs,*.sh} "$dir/test/scripts/"
    ln -s "$checkout" "$dir/candle"
    ln -s "$cache" "$dir/test/reference-cache"
    sed -i -e 's@path = "../candle-core"@path = "../candle/candle-core"@' \
        -e 's@path = "../candle-nn"@path = "../candle/candle-nn"@' "$dir/test/Cargo.toml"
}
