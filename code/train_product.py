import sys
from zympro.training.train_product import main

if __name__ == '__main__':
    if '--config' not in sys.argv:
        sys.argv.extend(['--config', 'configs/product.yaml'])
    main()
