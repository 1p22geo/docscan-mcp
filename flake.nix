{
  description = "Clean Python Environment (powered by nix-ld and uv)";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
    in
    {
      devShells.${system}.default = pkgs.mkShell {
	OLLAMA_HOST = "http://192.168.50.7:9000";
        buildInputs = with pkgs; [
          python3
          uv
          pyright
          ruff
        ];

        shellHook = ''
          echo "Python environment ready! (nix-ld is handling system libraries)"
          python --version
        '';
      };
    };
}
