{
  description = "Numerai Crypto: autoresearch harness + live submission, packaged with uv2nix";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };

    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      pyproject-nix,
      uv2nix,
      pyproject-build-systems,
      ...
    }:
    let
      inherit (nixpkgs) lib;
      forAllSystems = lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
        "x86_64-darwin"
      ];

      # The Python project lives in autoresearch/ (pyproject.toml + uv.lock).
      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ./autoresearch; };

      overlay = workspace.mkPyprojectOverlay { sourcePreference = "wheel"; };

      # Fixups for binary wheels that expect system libraries.
      pyprojectOverrides =
        pkgs: final: prev:
        {
          # LightGBM needs OpenMP: libgomp on Linux (found by autoPatchelf), and on macOS the
          # wheel loads @rpath/libomp.dylib, expecting Homebrew; point its rpath at nix's libomp.
          lightgbm = prev.lightgbm.overrideAttrs (old: {
            buildInputs = (old.buildInputs or [ ]) ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux [ pkgs.stdenv.cc.cc.lib ];
            postFixup = (old.postFixup or "") + lib.optionalString pkgs.stdenv.hostPlatform.isDarwin ''
              for f in $(find $out -name 'lib_lightgbm*.dylib'); do
                install_name_tool -add_rpath ${pkgs.llvmPackages.openmp}/lib "$f"
              done
            '';
          });
        };

      pythonSets = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in
        (pkgs.callPackage pyproject-nix.build.packages {
          python = pkgs.python312; # pyproject.toml: >=3.11,<3.13
        }).overrideScope
          (
            lib.composeManyExtensions [
              pyproject-build-systems.overlays.wheel
              overlay
              (pyprojectOverrides pkgs)
            ]
          )
      );
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          venv = pythonSets.${system}.mkVirtualEnv "numerai-crypto-autoresearch-env" workspace.deps.default;
        in
        {
          inherit venv;
          # + dev dependency group (ruff)
          dev-venv = pythonSets.${system}.mkVirtualEnv "numerai-crypto-autoresearch-dev-env" workspace.deps.all;

          # Predict the current live round with the latest *committed* models/live/ model.
          # Run from a checkout of this repo: `nix run . -- [--upload]`.
          submit = pkgs.writeShellApplication {
            name = "numerai-crypto-submit";
            runtimeInputs = [ pkgs.git ];
            text = ''
              root=$(git rev-parse --show-toplevel)
              cd "$root/autoresearch"
              exec ${venv}/bin/python predict_live.py "$@"
            '';
          };

          default = self.packages.${system}.submit;
        }
      );

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = lib.getExe self.packages.${system}.submit;
        };
      });

      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          python = pythonSets.${system}.python;
        in
        {
          # Nix-built env with all dependencies incl. dev (ruff); `uv` for editing pyproject.toml / uv.lock.
          default = pkgs.mkShell {
            packages = [
              self.packages.${system}.dev-venv
              pkgs.uv
              pkgs.git
            ];
            env = {
              UV_NO_SYNC = "1";
              UV_NO_CONFIG = "1";
              UV_PYTHON = python.interpreter;
              UV_PYTHON_DOWNLOADS = "never";
            };
            shellHook = ''
              unset PYTHONPATH
            '';
          };
        }
      );

      checks = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          venv = self.packages.${system}.venv;
        in
        {
          inherit (self.packages.${system}) venv submit;
          ruff = pkgs.runCommand "ruff-check" { } ''
            cd ${./autoresearch}
            ${self.packages.${system}.dev-venv}/bin/ruff check --no-cache .
            touch $out
          '';
          # Binary wheels (LightGBM/OpenMP, pyarrow, ...) actually load, and the code imports.
          imports = pkgs.runCommand "imports-check" { } ''
            cp ${./autoresearch/prepare.py} prepare.py
            ${venv}/bin/python -c '
            import lightgbm, numpy, pandas, pyarrow, scipy, numerapi, numerai_tools
            import prepare
            print("lightgbm", lightgbm.__version__, "pandas", pandas.__version__)
            '
            touch $out
          '';
        }
      );
    };
}
