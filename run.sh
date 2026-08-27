#!/bin/sh
set -eu
/app/init.sh
/app/train.sh
/app/test.sh
