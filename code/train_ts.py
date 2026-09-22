import sys
from zympro.training.train_ts import main

if __name__ == '__main__':
    if '--config' not in sys.argv:
        sys.argv.extend(['--config', 'configs/ts.yaml'])
    main()
