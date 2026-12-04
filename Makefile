.PHONY: eval test

eval:
	cd ai-service && python -u scripts/evaluate_all.py --seed 42 --split test

test:
	cd ai-service && python -m pytest tests/ -v --tb=short
	cd backend && npm run typecheck && npm test
	cd frontend && npm run build && npm run lint
